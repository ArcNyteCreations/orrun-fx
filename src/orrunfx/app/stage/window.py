# SPDX-License-Identifier: GPL-3.0-or-later
"""The Stage frame laid over the shot: two panels shaped like an L (owner's layout, 2026-12-23).

The top-left L: its arm holds the scene's name and the workspaces in whole words, its leg the tools as icons. The
bottom-right L is thin along the bottom (panels, playback, the frame ruler) and thickens into the right sidebar
(stage/sidebar.py): the object list over the properties, one panel. Inside the view the controls float with
nothing behind them (stage/hud.py). Clicking an object opens nothing over the shot: the sidebar describes it. A bottom panel is no card on the
shot either: the bottom arm's own top edge rises and the panel sits in it (owner, 2026-12-25).

The frame only shows and asks; MainWindow owns what happens (StageChrome takes callbacks). Slots never change
job and never move when the selection changes: each part is placed from the viewport's size alone.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from PySide6.QtCore import (
    QEasingCurve,
    QEvent,
    QObject,
    QPoint,
    QPropertyAnimation,
    QRect,
    QSize,
    Qt,
    QTimer,
    QVariantAnimation,
)
from PySide6.QtGui import QAction, QActionGroup, QGuiApplication, QPainter, QRegion
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMenu, QSizePolicy, QSpinBox, QVBoxLayout, QWidget

from ..theme import TOKENS
from ..icons import icon
from .components import MIN_TARGET, MenuSlide, PanelFrame, PanelL, HeatScale, MiniRuler, StageButton, state_mark, ui_font
from .areas_ui import AreaChrome, kind_button
from .bench import TAB_H, Bench, PinLayout, can_pin, clamp_share, pin_layout, view_shift
from .paint import colour
from .hud import AxisBall, HudButton, HudRow, HudText
from .selection import centre_third
from .sidebar import Sidebar, side_width
from ..widgets import WholeSpinBox, choice_name


@dataclass(frozen=True)
class Verb:
    name: str
    workspace: (
        str | None
    )  # the workspace it opens today; None = not built yet (the rail says so, honestly)
    tip: str
    drawers: tuple[str, ...] = ()  # the drawers the verb opens: its tools, docked at the edges
    group: str = "Modeling"  # the workspace tab it sits under (GROUPS)
    mode: str | None = None  # the object mode it puts the view in (Sculpt, Rig); None leaves Object mode


# The verbs in their fixed order, in five rail groups (bible v3, "Rail"). A verb whose tools are not built yet
# stays on the rail with a one-line reason: the lit verb is always true. Several verbs share a workspace and differ
# by their mode and their bench (stage/bench.py).
VERBS: tuple[Verb, ...] = (
    Verb("Model", "Layout", "Build the scene: Add puts objects in; select one to see its settings", group="Modeling"),
    Verb("Parts", "Layout", "Build from real parts on a hull: panels with a thickness and set gaps, bolts that cut their own holes, "
                            "ribs, hinges and a fit check", group="Parts", mode="parts"),
    Verb("Sculpt", "Layout", "Sculpt mode: brushes on any field, tissues on a Character Body  (F radius, Shift+F "
                             "strength, Ctrl inverts, Shift smooths)", group="Sculpting", mode="sculpt"),
    Verb("Paint", "Layout", "Paint mode: brushes, layers, folders and smart materials on any field  (E eraser, "
                            "I pick color, F radius, X mirror)", group="Texturing", mode="paint"),
    Verb("Dress", "Cloth", "The pattern window: draw panels, sew seams, pick fabrics", ("Pattern",), "Simulation"),
    Verb("Groom", "Groom", "Groom hair and fur: brushes on the shelf, drag on the skin. Shift smooths, Ctrl inverts",
         group="Simulation"),
    Verb("Rig", "Layout", "Rig mode: hinges, pistons and gears on the parts; drag to pose, I to key, P for physical",
         group="Rigging", mode="rig"),
    Verb("Pose", "Layout", "Pose a character: controls on the body, every joint in plain words, hands, feet and limits",
         ("Pose",), "Rigging"),
    Verb("Muscles", "Layout", "Give a character real muscle, fat and skin: set up, look under the skin, test the hard "
                            "poses, bake", ("Muscles",), "Rigging"),
    Verb("Animate", "Animate", "Pose characters on the body and edit their keys in the Dope Sheet (Timeline)",
         ("Timeline",), "Animation"),
    Verb("Simulate", "FX", "Solvers and the node network (Graph); a selected node's settings show in the sidebar",
         ("Graph",), "Simulation"),
    Verb("Terrain", "Layout", "The terrain bench: a big shot, the map card (plan, side, height, flow) and the "
                              "terrain Graph with the Terrain page", ("Graph",), "Terrain"),
    Verb("Layout", "Layout", "Lay out a big set: the object list beside the shot, the map a key away (Ctrl+M)",
         group="Layout"),
    Verb("Light", "Layout", "Light the shot: presets (studio, real world, epic, magical), lamps, sky and exposure "
                            "in the sidebar's Lighting tab; Lit or Rendered shows it", ("Lighting",), "Rendering"),
    Verb("Render", "Review", "Watch the shot in the film look, with the Timeline and the render settings",
         ("Timeline",), "Rendering"),
)
# the workspaces along the top, in Blender's order and in whole words
GROUPS = ("Layout", "Modeling", "Parts", "Sculpting", "Texturing", "Rigging", "Animation", "Simulation", "Terrain", "Rendering")
TAB_LEAD = {"Simulation": "Simulate", "Rendering": "Render"}  # the verb a tab opens first, where it is not its first one

# Drawers: name -> (side, what it holds). Their keys are rows in keymap.py. "side" is a tab of the right sidebar;
# "list" is the sidebar's object list, always there while the sidebar is.
DRAWERS = {
    "Find": ("list", "Every object in the scene, at the top of the sidebar"),
    "Pattern": ("bottom", "The 2D pattern window: panels, seams and fabrics"),
    "Lens": ("side", "The selected thing's settings"),
    "Timeline": ("bottom", "Frames, keys and playback; a selected character's keys in the Dope Sheet"),
    "Graph": ("bottom", "The node network"),
    "Map": ("bottom", "The scene map: every object around you from above, the side or in 3D  (Ctrl+M)"),
    "Library": ("bottom", "Everything reusable with its picture: objects, materials, lighting, effects, scenes  (Ctrl+Shift+L)"),
    "Spreadsheet": ("bottom", "The selected node's points, primitives and attributes as a table"),
    "Curves": ("bottom", "Animation curves of the selected object's keyed values"),
    "Agent": ("side", "What agents did on this scene, one undoable row per script"),
    "Render": ("side", "How the scene is rendered: samples, light paths, motion blur and color"),
    "Output": ("side", "What a render makes: the picture's size, its frames, and the files it writes"),
    "Terrain": ("side", "Pick a landform or a real place, shape and paint it, change its settings, build and export it"),
    "Lighting": ("side", "The shot's light: presets, lights and exposure"),
    "World": ("side", "What surrounds the scene: a color, an HDRI or a sky, the night, fog and the backdrop"),
    "Cameras": ("side", "The shot's cameras: ready shots, lenses, rigs, shake, cuts, takes and guides"),
    "Person": ("side", "People: their body, age, clothes, hair, moves, poses, face and lines"),
    "Pose": ("side", "The selected character's joints, hands and feet, by map, slider or number"),
    "Muscles": ("side", "Simulated muscle, fat and skin of the selected character: set-up, layers, feel and test poses"),
}

# the bottom arm holds up to four panels, side by side: one that shows things (left) and one that edits (right) go together
# by themselves, any other two when asked (a panel's Split button, or Shift+click on a panel's button)
LOW_MOST = 4
SHELF = ("Pattern", "Map", "Library")


def drawer_slot(name: str) -> str:
    """Panels with the same slot take each other's place; panels with different slots stay open together."""
    side = DRAWERS[name][0]
    return "shelf" if name in SHELF else side


def low_names() -> list[str]:
    """The panels that open in the bottom arm."""
    return [n for n, (side, _t) in DRAWERS.items() if side == "bottom"]


def panel_word(name: str) -> str:
    """A panel's name as its button and tab say it."""
    return ARM_ICONS[name][1] if name in ARM_ICONS else TAB_WORDS.get(name, name)


def _n(key: str) -> int:
    """A size token as an int (TOKENS holds strings and numbers)."""
    return int(TOKENS[key])


MARGIN = 8  # px between a frame part and the window edge (4 px grid)
DRAWER_MAX = 0.25  # the Timeline, Curves and Spreadsheet open at a quarter of the window's height at most
DRAWER_TALL = {"Graph": 0.34, "Library": 0.36, "Map": 0.36, "Pattern": 0.45}  # these need more room to work in
VIEW_LEAST = 160  # px of the view that a bottom drawer dragged taller always leaves
COMPACT_W = 1400  # a small window: the centre of the shot is kept clearer (bible "1366 x 768")
LEG_CELL = 36  # px of one icon on the tool column (every target is at least 32 px)
LEG_WRAP = 2  # icons side by side the tool column goes to for a raised bottom arm; past that the arm starts beside it
LEG_RULE = 9  # px a rule between two sections of tools takes
SIDE_LEAST = 260  # px the sidebar never gets narrower than
LOW_LEAST = 420  # px each of two panels in the bottom arm keeps: room for the title row of Nodes
PAD = 6  # px from the L's outline to its controls: the edge and a little air

# leg icons at small widths (Blender's GPL set, icons.py); every icon button keeps its word as its name
VERB_ICONS = {"Model": "mesh_cube", "Parts": "parts_panel", "Sculpt": "sculptmode_hlt", "Dress": "mod_cloth", "Groom": "outliner_data_curve",
              "Rig": "armature_data", "Animate": "keyframe_hlt", "Simulate": "physics", "Paint": "tpaint_hlt",
              "Light": "radiobut_on", "Render": "render_animation", "Terrain": "mesh_grid", "Layout": "outliner",
              "Muscles": "mod_simpledeform", "Pose": "pose_hlt"}


def _divider() -> QWidget:
    """A 1 px line between groups in a bar (file and edit | scene | history | search | drawers)."""
    d = QWidget()
    d.setObjectName("stageDivider")
    d.setFixedSize(1, _n("size.row") - 8)
    d.setStyleSheet(f"background: {TOKENS['panel.edge']};")
    return d


KIND_W = 48  # px the type picker takes before the tabs of a pinned group


class Drawer(PanelFrame):
    """A drawer: a panel in a fixed slot over the shot (design bible "Timeline drawer and panels").

    It holds an existing panel (the outliner, the properties, the timeline, the node network), has a title, a
    close button and a mono footer caption, and slides in from its edge when it opens. A bottom drawer (Timeline,
    Graph) has no face of its own: it lies inside the bottom arm, whose top edge rises for it. None auto-hides or
    moves at rest.
    """

    def __init__(
        self, name: str, side: str, host: QWidget, on_close: Callable[[], None]
    ):
        super().__init__(host)
        self.name = name
        self.side = side
        self.setObjectName("stageDrawer")
        self.setProperty("side", side)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(
            _n("space.2"), _n("space.2"), _n("space.2"), _n("space.1")
        )
        lay.setSpacing(_n("space.1"))
        head = QHBoxLayout()
        head.setContentsMargins(_n("space.2"), 0, 0, 0)
        self.tab_gap = QWidget()  # in a pinned frame: where the frame's tabs stand in this row
        self.tab_gap.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.tab_gap.hide()
        head.addWidget(self.tab_gap)
        self.title = QLabel(panel_word(name))  # the word its button on the arm has
        self.title.setObjectName("drawerTitle")
        tf = ui_font("size.md", bold=True)
        self.title.setFont(tf)
        head.addWidget(self.title)
        head.addStretch(1)
        self.close_btn = StageButton("×", f"Close {name}")
        self.close_btn.setProperty("bare", True)  # a quiet glyph, not a boxed web-modal "x"
        self.close_btn.clicked.connect(lambda _=False: on_close())  # clicked sends a bool: never pass it on
        head.addWidget(self.close_btn)
        self.head = head
        lay.addLayout(head)
        self.body_lay = QVBoxLayout()
        self.body_lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(self.body_lay, 1)
        self.caption = QLabel("")
        self.caption.setObjectName("drawerCaption")
        lay.addWidget(self.caption, 0, Qt.AlignRight)
        self.body: QWidget | None = None
        self.target = QRect()
        self._anim = QPropertyAnimation(self, b"pos", self)
        self._anim.setEasingCurve(
            QEasingCurve.OutCubic
        )  # fast, then settles; no bounce
        self._anim.finished.connect(self._settled)
        self._closing = False
        # side drawers resize from their inner edge (judges 12-13: the Pattern window could not be resized);
        # the edge is the drawer's own margin, so no extra child widget sits over the panel
        self.on_resize: Callable[[int | None], None] | None = None  # set by StageChrome
        self.on_resized: Callable[[], None] | None = None  # the drag ended
        self.resizable = side in ("left", "right", "bottom")
        # a side card shrinks to what it holds (owner, phase 4: an empty Lens was a tall empty slab): fit() gives
        # the body's content height in px; None = take the whole side
        self.fit: Callable[[], int] | None = None
        self._drag: tuple[float, int] | None = None
        if self.resizable:
            self.setMouseTracking(True)
        self.hide()

    def title_room(self, width: int) -> QRect:
        """The free part of the title row, between the title and the buttons, at this panel width."""
        gap, used = _n("space.2"), 0
        for i in range(self.head.count()):
            item: Any = self.head.itemAt(i)
            w = item.widget()
            if w is not None and w is not self.title and not w.isHidden():
                used += w.sizeHint().width() + self.head.spacing()
        left = 2 * gap + self.title.sizeHint().width() + 2 * gap
        return QRect(left, 0, max(0, width - left - used - 3 * gap), _n("size.row"))

    GRIP = 8  # px of the inner edge that resize the drawer

    def on_grip(self, x: float, y: float = 1e9) -> bool:
        if not self.resizable:
            return False
        if self.side == "bottom":
            return y <= self.GRIP
        return x >= self.width() - self.GRIP if self.side == "left" else x <= self.GRIP

    def _at(self, e) -> float:
        return e.globalPosition().y() if self.side == "bottom" else e.globalPosition().x()

    def mouseMoveEvent(self, e):
        if self._drag is not None and self.on_resize is not None:
            d = int(self._at(e) - self._drag[0])
            self.on_resize(self._drag[1] + (d if self.side == "left" else -d))
            return
        if self.on_grip(e.position().x(), e.position().y()):
            self.setCursor(Qt.CursorShape.SizeVerCursor if self.side == "bottom" else Qt.CursorShape.SizeHorCursor)
            size = "height" if self.side == "bottom" else "width"
            self.setToolTip(f"Drag to resize {TAB_WORDS.get(self.name, self.name)}; double-click for its usual {size}")
        else:
            self.unsetCursor()
            self.setToolTip("")
        super().mouseMoveEvent(e)

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self.on_grip(e.position().x(), e.position().y()):
            self._drag = (self._at(e), self.height() if self.side == "bottom" else self.width())
            return
        super().mousePressEvent(e)

    def mouseReleaseEvent(self, e):
        if self._drag is not None:
            self._drag = None
            if self.on_resized is not None:
                self.on_resized()
            return
        super().mouseReleaseEvent(e)

    def mouseDoubleClickEvent(self, e):
        if self.on_grip(e.position().x(), e.position().y()) and self.on_resize is not None:
            self.on_resize(None)
            if self.on_resized is not None:
                self.on_resized()
            return
        super().mouseDoubleClickEvent(e)

    def add_header_button(self, b: QWidget) -> None:
        """A tool button in the title row, left of the close button (the Graph's Frame all)."""
        self.head.insertWidget(self.head.indexOf(self.close_btn), b)

    def set_body(self, w: QWidget | None) -> QWidget | None:
        """Put a panel in the drawer (None takes it out); returns the panel it held before."""
        old = self.body
        if old is not None:
            self.body_lay.removeWidget(old)
            old.setParent(None)
        self.body = w
        if w is not None:
            w.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            self.body_lay.addWidget(w)
            w.show()
        return old

    def fit_height(self) -> int | None:
        """The card's height that shows all its content: the body's content plus the title row and caption."""
        if self.fit is None:
            return None
        lay = self.layout()
        assert lay is not None
        m = lay.contentsMargins()
        chrome = (m.top() + m.bottom() + self.close_btn.sizeHint().height() + self.caption.sizeHint().height()
                  + 2 * lay.spacing())
        return int(self.fit()) + chrome

    def set_caption(self, text: str) -> None:
        self.caption.setText(text)

    def _offset(self) -> QPoint:
        d = _n("space.3") * 2
        return {"left": QPoint(-d, 0), "right": QPoint(d, 0), "bottom": QPoint(0, d)}[
            self.side
        ]

    def open_at(self, rect: QRect, animate: bool) -> None:
        """Show in its slot; slide in from its edge when animate (only when it opens, never at rest)."""
        was_open = self.isVisible() and not self._closing
        self._closing = False
        if (
            was_open and self._anim.state() == QPropertyAnimation.Running
        ):  # still sliding in: retarget, no jump
            self.target = QRect(rect)
            self.resize(rect.size())
            self._anim.setEndValue(rect.topLeft())
            return
        self.target = QRect(rect)
        if was_open or not animate:
            self._anim.stop()
            self.setGeometry(rect)
            self.show()
            return
        self.setGeometry(rect.translated(self._offset()))
        self.show()
        self.raise_()
        self._anim.stop()
        self._anim.setDuration(_n("motion.drawer"))
        self._anim.setStartValue(rect.topLeft() + self._offset())
        self._anim.setEndValue(rect.topLeft())
        self._anim.start()

    def close_(self, animate: bool) -> None:
        if not self.isVisible():
            return
        if not animate:
            self._anim.stop()
            self.hide()
            return
        self._closing = True
        self._anim.stop()
        self._anim.setDuration(_n("motion.drawer") * 3 // 4)
        self._anim.setStartValue(self.pos())
        self._anim.setEndValue(self.target.topLeft() + self._offset())
        self._anim.start()

    def _settled(self) -> None:
        if self._closing:
            self._closing = False
            self.hide()
            self.move(self.target.topLeft())

    @property
    def is_open(self) -> bool:
        return self.isVisible() and not self._closing

    pinned = False  # inside a pinned frame: the frame draws the panel and the tabs name it

    def set_pinned(self, on: bool) -> None:
        """In a pinned frame the drawer is a page of it: no face of its own, no title (its tab says it), no close
        (the frame's menu closes); its tool buttons stay in its head row."""
        on = bool(on)
        if on == self.pinned:
            return
        self.pinned = on
        self.title.setVisible(not on)
        self.close_btn.setVisible(not on)
        self.tab_gap.setVisible(on)
        self.resizable = not on
        if not on:
            self.clearMask()
            self.head.setContentsMargins(_n("space.2"), 0, 0, 0)
        self.layout().setContentsMargins(_n("space.2"), 0 if on else _n("space.2"), _n("space.2"), _n("space.1"))
        self.update()

    def share_row(self, x0: int, x1: int, free: int) -> None:
        """Pinned: this row is the frame's tab row too. Its tabs stand from ``x0`` to ``x1`` and take their own clicks; the
        last ``free`` px are the frame's menu."""
        first = self.head.itemAt(0)
        kind = first.widget() if first is not None else None
        kind_w = kind.sizeHint().width() if kind is not None and kind is not self.tab_gap else 0
        self.head.setContentsMargins(max(0, x0 - kind_w - _n("space.2") - self.head.spacing()), 0, free, 0)
        self.tab_gap.setFixedSize(max(1, x1 - x0), TAB_H)
        whole = QRegion(self.rect())
        self.setMask(whole - QRegion(x0, 0, x1 - x0, TAB_H) - QRegion(self.width() - free, 0, free, TAB_H) if free else
                     whole - QRegion(x0, 0, x1 - x0, TAB_H))

    in_area = False  # in an area of the view: a panel of its own, sized by the borders round it

    def set_area(self, on: bool) -> None:
        if on != self.in_area:
            self.in_area = on
            self.resizable = not on and not self.pinned
            self.clearMask()
            self.update()

    def paintEvent(self, _event) -> None:
        if self.pinned:  # the frame behind it is the panel
            return
        if self.side == "bottom" and not self.in_area:  # the L behind it is the panel; focus shows as a line under the title
            if self.focused:
                g = self.title.geometry()
                p = QPainter(self)
                p.fillRect(QRect(g.left(), g.bottom() + 1, self.title.sizeHint().width(), 2), colour(str(TOKENS["text.value"])))
                p.end()
            return
        super().paintEvent(_event)


class PinFrame(PanelFrame):
    """The one frame a bench pins to the right or bottom edge (bible v3, section 2).

    It holds one or more groups (stacked when pinned right, in a row when pinned bottom), each with a row of tabs
    naming its panels; the panels themselves are the drawers, placed by StageChrome inside each group. One "..."
    menu per frame (Float, Pin right, Pin bottom, Window, Close): no pin/window/close buttons per panel (judges).
    Its inner edge drags to resize the frame, and a hairline between two groups drags to move the split."""

    GRIP = 8

    def __init__(self, host: QWidget, chrome: StageChrome):
        super().__init__(host)
        self.setObjectName("stagePinFrame")
        self.chrome = chrome
        self.lay: PinLayout | None = None
        self.edge = "right"
        self.tabs: list[list[StageButton]] = []
        self.more = StageButton("⋯", "This frame: float it, pin it to the other edge, send it to a window or close it")
        self.more.setObjectName("stagePinMore")
        self.more.setAccessibleName("Frame Menu")
        self.more.setProperty("bare", True)
        self.more.setParent(self)
        self.more.clicked.connect(lambda _=False: self.menu().popup(self.more.mapToGlobal(self.more.rect().bottomLeft())))
        self._drag: tuple[str, int, float, int] | None = None  # (what, divider index, start px, start value)
        self.setMouseTracking(True)
        self.hide()

    # -- tabs --------------------------------------------------------------------------------------------------
    def set_groups(self, groups: list[list[str]], active: list[str]) -> None:
        names = [[b.text() for b in row] for row in self.tabs]
        if names != [[TAB_WORDS.get(n, n) for n in g] for g in groups]:
            for row in self.tabs:
                for b in row:
                    b.setParent(None)
                    b.deleteLater()
            self.tabs = []
            for gi, g in enumerate(groups):
                row = []
                for n in g:
                    b = StageButton(TAB_WORDS.get(n, n), DRAWERS.get(n, ("", n))[1], checkable=True, kind="slab")
                    b.setObjectName(f"stageTab_{n}")
                    b.setAccessibleName(f"{n} tab")
                    b.setProperty("bare", True)
                    b.setParent(self)
                    b.clicked.connect(lambda _=False, i=gi, name=n: self.chrome.show_tab(i, name))
                    b.show()
                    row.append(b)
                self.tabs.append(row)
        for row, a in zip(self.tabs, active):
            for b in row:
                b.setChecked(b.objectName() == f"stageTab_{a}")

    def tab_buttons(self) -> list[StageButton]:
        return [b for row in self.tabs for b in row]

    def place_in(self, lay: PinLayout, edge: str) -> None:
        self.lay, self.edge = lay, edge
        self.setGeometry(lay.frame)
        o = lay.frame.topLeft()
        pad = _n("space.2")
        for gi, (row, tr) in enumerate(zip(self.tabs, lay.tabs)):
            x = tr.left() - o.x() + pad + KIND_W
            for b in row:
                b.adjustSize()
                b.setGeometry(x, tr.top() - o.y() + (tr.height() - b.height()) // 2, b.width(), b.height())
                x += b.width() + _n("space.1")
        # the one menu: in the first group's tab row when pinned right, the last one's when pinned bottom (boards)
        tr = lay.tabs[0 if edge == "right" else -1] if lay.tabs else QRect(o, lay.frame.size())
        self.more.adjustSize()
        self.more.move(tr.right() - o.x() - pad - self.more.width(), tr.top() - o.y() + (tr.height() - self.more.height()) // 2)
        self.more.raise_()
        self.show()
        self.update()

    def share_row(self, d: Drawer) -> None:
        """Fit a shown panel's tools round the tabs of its group."""
        x = d.x() - self.x()
        for row, tr in zip(self.tabs, self.lay.tabs if self.lay is not None else ()):
            r = tr.translated(-self.pos())
            if row and r.left() <= x <= r.right():
                menu = self.more.width() + _n("space.2") if r.contains(self.more.geometry().center()) else 0
                d.share_row(row[0].x() - x, row[-1].geometry().right() + 1 - x, menu)

    def menu(self) -> QMenu:
        m = QMenu(self)
        m.setObjectName("stagePinMenu")
        ch = self.chrome
        a = m.addAction("Float", ch.unpin)
        a.setToolTip("The panels go back to floating cards over the shot")
        for edge in ("right", "bottom"):
            a = m.addAction(f"Pin {edge}", lambda e=edge: ch.pin_to(e))
            a.setCheckable(True)
            a.setChecked(ch.bench.edge == edge)
        send = ch.on_window
        if send is not None:
            m.addAction("Send to a Window", lambda: send(ch.bench.pinned()))
        m.addSeparator()
        m.addAction("Close", ch.close_pinned)
        return m

    # -- painting: one panel, hairlines between groups and under each tab row -------------------------------
    def paintEvent(self, _event) -> None:
        if self.edge != "bottom":  # at the bottom it lies in the raised arm of the L, which is the panel
            super().paintEvent(_event)
        if self.lay is None:
            return
        p = QPainter(self)
        o = self.lay.frame.topLeft()
        rule = colour(str(TOKENS["flat.rule"]))
        for d in self.lay.dividers:
            p.fillRect(d.translated(-o), rule)
        for tr in self.lay.tabs:
            r = tr.translated(-o)
            p.fillRect(QRect(r.left() + _n("space.2"), r.bottom(), r.width() - 2 * _n("space.2"), 1), rule)
        p.end()

    # -- resizing --------------------------------------------------------------------------------------------
    def _hit(self, pos) -> tuple[str, int] | None:
        x, y = pos.x(), pos.y()
        if self.edge == "right" and x <= self.GRIP:
            return ("edge", 0)
        if self.edge == "bottom" and y <= self.GRIP:
            return ("edge", 0)
        if self.lay is not None:
            o = self.lay.frame.topLeft()
            for i, d in enumerate(self.lay.dividers):
                r = d.translated(-o).adjusted(-4, -4, 4, 4)
                if r.contains(pos.toPoint()):
                    return ("split", i)
        return None

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self._drag is not None:
            what, i, start, _v = self._drag
            g = e.globalPosition()
            now = g.x() if self.edge == "right" else g.y()
            if what == "edge":
                self.chrome.drag_share(self._drag[3] - (now - start))
            else:
                self.chrome.drag_split(i, now - start, self._drag[3])
            return
        hit = self._hit(pos)
        if hit is None:
            self.unsetCursor()
        elif (hit[0] == "edge") == (self.edge == "right"):
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        else:
            self.setCursor(Qt.CursorShape.SizeVerCursor)
        super().mouseMoveEvent(e)

    def mousePressEvent(self, e):
        hit = self._hit(e.position()) if e.button() == Qt.MouseButton.LeftButton else None
        if hit is not None and self.lay is not None:
            g = e.globalPosition()
            start = g.x() if self.edge == "right" else g.y()
            size = self.lay.frame.width() if self.edge == "right" else self.lay.frame.height()
            if hit[0] == "split":
                d = self.lay.dividers[hit[1]]
                size = d.left() if self.edge == "bottom" else d.top()
            self._drag = (hit[0], hit[1], start, size)
            return
        super().mousePressEvent(e)

    def mouseReleaseEvent(self, e):
        if self._drag is not None:
            self._drag = None
            self.chrome.bench_changed()
            return
        super().mouseReleaseEvent(e)

    def mouseDoubleClickEvent(self, e):
        hit = self._hit(e.position())
        if hit is not None and hit[0] == "edge":
            self.chrome.drag_share(None)
            self.chrome.bench_changed()
            return
        super().mouseDoubleClickEvent(e)


# tab words where the drawer's name is not what the boards print
TAB_WORDS = {"Graph": "Node Editor", "Curves": "Graph Editor", "Map": "Scene Map", "Lens": "Properties", "Find": "Outliner"}


MODE_ROW = (
    ("object", "Object Mode", "Object mode: pick, place and move whole objects  (Tab: Edit mode, Ctrl+Tab: the mode pie)"),
    ("edit", "Edit Mode", "Edit mode: faces, edges, corners and parts of a field model  (Tab)"),
    ("sculpt", "Sculpt Mode", "Sculpt mode: brushes on any field, tissues on a Character Body  (F radius, Shift+F "
                              "strength, Ctrl inverts, Shift smooths)"),
    ("paint", "Texture Paint", "Paint mode: brushes, layers, folders and smart materials on any field  (E eraser, I pick "
                            "color, F radius, X mirror)"),
    ("parts", "Parts Mode", "Parts mode: panels, bolts, ribs and hinges that fit, on a base shape  (P panel, K split, F bolt, R rib, H hinge, C check)"),
    ("rig", "Rig Mode", "Rig mode: hinges, pistons and gears on the parts; drag to pose, I to key, P for physical"),
    ("curve", "Curve Mode", "Curve mode: click points of a Spline, drag points and handles; E extrude, C close"),
    ("retopo", "Retopo Mode", "Retopo mode: four clicks on the surface make a quad; R relax, M mirror, U UV layout"),
    ("land", "Terrain Mode", "Terrain mode: paint and draw on your own maps, terrain masks and splines, right on the ground"),
    ("plant", "Plant Mode", "Plant mode: draw branches onto a tree, or trim them off"),
    ("village", "Village Mode", "Village mode: pick a building of a village, move it, turn it, change it or take it out"),
    ("crack", "Fracture Mode", "Fracture mode: drag a line over a solid that can break, and it breaks along it"),
)

# the bottom arm's panel buttons: drawer -> (icon, the name people look for)
ARM_ICONS = {"Library": ("file_folder", "Library"), "Graph": ("nodetree", "Node Editor"), "Map": ("view_ortho", "Scene Map"),
             "Timeline": ("time", "Timeline"), "Pattern": ("mod_cloth", "Pattern")}


@dataclass(frozen=True)
class LegTool:
    """One icon on the tool column: what MainWindow offers for the workspace, the mode and the selection."""

    key: str
    word: str
    icon: str
    tip: str
    on: bool = False  # the tool in hand
    section: int = 0  # a rule is drawn where this changes


class StageChrome(QObject):
    """The frame parts, as children of the viewport, placed on every resize."""

    def __init__(
        self,
        host: QWidget,
        on_verb: Callable[[str], None],
        on_drawer: Callable[[str], None],
        on_search: Callable[[], None],
        menu=None,
    ):
        super().__init__(host)
        self.host = host
        self.on_verb = on_verb
        self.on_drawer = on_drawer
        self.on_place: Callable[[], None] | None = None  # called after the parts move (others dodge them)
        self.on_scrub: Callable[[int], None] | None = None  # the ruler moved the playhead
        self.on_view_mode: Callable[[str], None] | None = None  # a view-mode button, top right of the view
        self.on_mode: Callable[[str], None] | None = None  # the mode menu
        self.has_person: Callable[[], bool] = lambda: False  # a character is selected
        self.on_tool: Callable[[str], None] | None = None  # an icon on the tool column
        self.on_range: Callable[[int, int], None] | None = None  # Start or End was typed
        self.on_transport: Callable[[str], None] | None = None  # start, prev, next, end
        # a bottom drawer opened or closed: lift the shot by this many px (0: back), animated or not (bible:
        # the view shifts up as the drawer opens and returns when it closes; the camera moves at no other time)
        self.on_view_lift: Callable[[int | tuple[int, int], bool], None] | None = None
        self._lift_for: str | None = None  # the bottom drawer the current lift was made for
        self.compact = False  # a small window (below COMPACT_W)
        self.full: set[str] = set()  # drawers in full view (the Graph: the stage is the network, N3)
        self.open: list[str] = []
        self.side_w: int | None = None  # the user's sidebar width (its inner edge drags); None: the usual one
        self._build_main(on_search, menu)
        self._build_bottom()
        self._build_hud()
        self.drawers: dict[str, Any] = {
            name: self.sidebar.pages[name] if side == "side" else Drawer(name, side, host, lambda n=name: self.on_drawer(n))
            for name, (side, _tip) in DRAWERS.items() if side != "list"
        }
        self.low_height: int | None = None  # px the user dragged the bottom drawers to; None: each one's usual height
        self.widths: dict[str, int] = {}  # side drawers the user resized (their grip): name -> width
        for name, d in self.drawers.items():
            if d.resizable:
                d.on_resize = lambda w, n=name: self.resize_drawer(n, w)
                d.on_resized = self.drawer_resized
        self.kind_btns: dict[str, HudButton] = {}  # what each bottom panel's area shows, in its title row
        self.on_replace: Callable[[str, str], None] | None = None  # (this bottom panel, by that one)
        self.on_width: Callable[[], None] | None = None  # the window has another size
        self.on_split: Callable[[str], None] | None = None  # open this panel beside the one that is open
        self.split_btns: dict[str, StageButton] = {}
        for name in low_names():
            b = self.split_btns[name] = self._icon_button(
                "split_vertical", "Split: open another panel beside this one. Shift+click on a panel's button does it too", "Split", size=16)
            b.setProperty("bare", True)
            b.clicked.connect(lambda _=False, n=name, b=b: self.split_menu(n).popup(b.mapToGlobal(b.rect().bottomLeft())))
            self.drawers[name].add_header_button(b)
        self.animate = True  # drawers slide on open and close (off: Reduce motion, tests that need geometry now)
        self.parts = (self.main_l, self.view_l)
        self.split = AreaChrome(self, host)  # the areas between the Ls: views and editors
        self.kind_btn = kind_button("view")
        self.kind_btn.clicked.connect(lambda: self.split.kind_menu(self.split.main() or 1).popup(
            self.kind_btn.mapToGlobal(self.kind_btn.rect().bottomLeft())))
        self.hud_left.lay.insertWidget(0, self.kind_btn)
        for w in (self.hud_left, self.hud_right, self.axis_ball, *self.nav_buttons.values(), *self.hud_left.findChildren(HudButton),
                  *self.hud_right.findChildren(HudButton)):  # the live view is then the one these belong to
            w.installEventFilter(self.split)
        for name in low_names():
            b = kind_button(name)
            b.setParent(host)
            b.clicked.connect(lambda _=False, n=name, b=b: self.editor_menu(n).popup(b.mapToGlobal(b.rect().bottomLeft())))
            self.drawers[name].head.insertWidget(0, b)
            self.kind_btns[name] = b
        # benches (bible v3): the verb's arrangement; a pinned frame takes one edge and the shot keeps the rest
        self.bench = Bench()
        self.pin_frame = PinFrame(host, self)
        self.on_bench: Callable[[Bench], None] | None = None  # the user changed the bench (pin, tab, size, close)
        self.on_tab: Callable[[str], None] | None = None  # a tab of the pinned frame was picked
        self.on_window: Callable[[list[str]], None] | None = None  # "Send to a window" (set when it is available)
        self._shift_key: tuple | None = None
        self.on_pin_state: Callable[[bool], None] | None = None  # the window crossed the pinning width
        self._built = True
        for w in self.parts:
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._cached: int | None = None
        self.set_camera("persp")
        self.set_scene("Untitled", saved="")
        self.set_status("cooked", "Ready", 0, 0)
        host.installEventFilter(self)
        self.place()

    # -- building ------------------------------------------------------------------------------------
    @staticmethod
    def _icon_button(glyph: str, tip: str, name: str, checkable: bool = False, size: int = 18) -> StageButton:
        b = StageButton("", tip, checkable=checkable, kind="slab")
        b.setAccessibleName(name)
        b.setIcon(icon(glyph, size=size))
        b.setIconSize(QSize(size, size))
        b.setProperty("quiet", True)
        b.setProperty("tag", "below")  # its name and key show beside it at once (NameTag)
        return b

    def _build_main(self, on_search, menu) -> None:
        """The top-left L: the scene's name and the workspaces along the top, the tools down the side as icons."""
        self.rims = [_Rim(self.host) for _ in range(4)]  # under the bars, so no line of the view shows past them
        self.main_l = PanelL("tl", self.host)
        self.main_l.setObjectName("stageMainL")
        al = self._arm_lay = QHBoxLayout(self.main_l.arm)
        al.setContentsMargins(0, 0, 0, 0)
        al.setSpacing(0)
        gap = _n("space.1")
        self.menu_btn = StageButton("☰", "Menus", kind="slab")
        self.menu_btn.setAccessibleName("Menus")
        self.menu_btn.setProperty("quiet", True)
        if menu is not None:
            self.menu_btn.setMenu(menu)
            self.menu_btn.setPopupMode(StageButton.ToolButtonPopupMode.InstantPopup)
        al.addWidget(self.menu_btn)
        self.bar_menus: dict[str, StageButton] = {}  # File, Edit, Render... as words, where the bar has the room (add_bar_menus)
        self.bar_slide = MenuSlide(self, lambda: list(self.bar_menus.values()))
        al.addSpacing(_n("space.2"))
        self.scene_label = QLabel("")
        self.scene_label.setObjectName("stageScene")
        self.scene_label.setFont(ui_font("size.md", bold=True))
        al.addWidget(self.scene_label)
        al.addSpacing(gap)
        self.saved_label = QLabel("")
        self.saved_label.setObjectName("stageSaved")
        self.saved_label.setFont(ui_font("size.xs"))
        al.addWidget(self.saved_label)
        al.addSpacing(_n("space.2"))
        self.tab_buttons: dict[str, StageButton] = {}
        for name in GROUPS:
            members = [v for v in VERBS if v.group == name]
            b = StageButton(name, f"{name}: " + ("; ".join(v.tip for v in members) if len(members) == 1 else
                                                 ", ".join(v.name for v in members)), checkable=True, kind="slab")
            b.setObjectName(f"stageTab_{name}")
            b.setProperty("quiet", True)
            b.setProperty("tab", True)
            b.clicked.connect(lambda _=False, g=name: self._tab(g))
            al.addWidget(b)
            self.tab_buttons[name] = b
        # the workspaces that do not fit a small window, in whole words, one click away (never cut to a letter)
        self.more_tabs = StageButton("More", "The other workspaces", kind="slab")
        self.more_tabs.setObjectName("stageMoreTabs")
        self.more_tabs.setAccessibleName("More Workspaces")
        self.more_tabs.setProperty("quiet", True)
        self.more_tabs.clicked.connect(self._more_tabs_menu)
        self.more_tabs.setVisible(False)
        al.addWidget(self.more_tabs)
        al.addStretch(1)
        self.undo_btn = self._icon_button("loop_back", "Undo  (Ctrl+Z)", "Undo")
        self.redo_btn = self._icon_button("loop_forwards", "Redo  (Ctrl+Shift+Z)", "Redo")
        self.search_btn = self._icon_button("viewzoom", "Search objects, shapes and commands  (Ctrl+K)", "Search")
        self.search_btn.clicked.connect(on_search)
        for b in (self.undo_btn, self.redo_btn, self.search_btn):
            al.addWidget(b)
        # the leg: this workspace's kinds of work (only where it has more than one), a rule, then the tools
        self._last_verb: dict[str, str] = {}
        self.open_group = VERBS[0].group
        self.verb_buttons: dict[str, StageButton] = {}
        for v in VERBS:
            b = self._icon_button(VERB_ICONS[v.name], f"{v.name}: {v.tip}", v.name, checkable=True)
            b.setObjectName(f"stageVerb_{v.name}")
            b.setProperty("tag", "right")
            b.setParent(self.main_l.leg)
            b.clicked.connect(lambda _=False, n=v.name: self.on_verb(n))
            b.hide()
            self.verb_buttons[v.name] = b
        self.tools: list[LegTool] = []
        self.tool_buttons: dict[str, StageButton] = {}
        self._rules: list[QWidget] = []

    def _build_bottom(self) -> None:
        """The bottom-right L: panels, playback and the frame ruler along the bottom, then the right sidebar."""
        self.view_l = PanelL("br", self.host)
        self.view_l.setObjectName("stageViewL")
        bl = self._bottom_lay = QHBoxLayout(self.view_l.arm)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(2)
        self.drawer_buttons: dict[str, StageButton] = {}
        for name, (glyph, word) in ARM_ICONS.items():
            b = self._icon_button(glyph, f"{word}: {DRAWERS[name][1]}", word, checkable=True)
            b.setObjectName(f"stagePanel_{word}")
            b.setProperty("tag", "above")
            b.clicked.connect(lambda _=False, n=name: self._panel_button(n))
            bl.addWidget(b)
            self.drawer_buttons[name] = b
        self.drawer_buttons["Pattern"].setVisible(False)  # only while dressing: elsewhere it has nothing to show
        self.map_btn, self.library_btn = self.drawer_buttons["Map"], self.drawer_buttons["Library"]
        bl.addSpacing(_n("space.1"))
        bl.addWidget(_divider())
        bl.addSpacing(_n("space.1"))
        self.transport: dict[str, StageButton] = {}
        for key, glyph, tip, word in (("start", "rew", "Jump to the start  (Shift+Left)", "Jump to start"),
                                      ("prev", "frame_prev", "Previous frame  (,)", "Previous frame"),
                                      ("play", "play", "Play or pause the shot  (Space)", "Play"),
                                      ("next", "frame_next", "Next frame  (.)", "Next frame"),
                                      ("end", "ff", "Jump to end  (Shift+Right)", "Jump to end")):
            b = self._icon_button(glyph, tip, word)
            if key != "play":
                b.clicked.connect(lambda _=False, k=key: self.on_transport(k) if self.on_transport is not None else None)
            bl.addWidget(b)
            self.transport[key] = b
        self.play_btn = self.transport["play"]
        self.play_btn.setObjectName("stagePlay")
        self.play_btn.setProperty("quiet", False)
        self.play_btn.setProperty("primary", True)
        self._playing = False
        bl.addSpacing(_n("space.1"))
        self.frame_field = self._frame_box("Frame", "The current frame: type one to go there")
        self.frame_field.valueChanged.connect(self._scrub)
        bl.addWidget(self.frame_field)
        bl.addSpacing(_n("space.1"))
        self.ruler = MiniRuler()
        self.ruler.scrubbed.connect(self._scrub)
        bl.addWidget(self.ruler, 1)
        # Jobs: what runs in the background (cooks, bakes, renders, wedges, agent scripts); hidden while idle
        self.jobs_btn = StageButton("", "What runs in the background. Click for the list; each row can be stopped")
        self.jobs_btn.setObjectName("stageJobs")
        self.jobs_btn.setMaximumWidth(260)
        self.jobs_btn.setVisible(False)
        self.jobs_btn.clicked.connect(lambda _=False: self.jobs_menu().popup(
            self.jobs_btn.mapToGlobal(self.jobs_btn.rect().topLeft())))
        self.jobs: list = []
        bl.addWidget(self.jobs_btn)
        self.cancel_btn = StageButton("Cancel", "Stop what is running; the frames done so far are kept  (Esc)")
        self.cancel_btn.setObjectName("stageCancel")
        self.cancel_btn.setVisible(False)  # only while a cook runs
        bl.addWidget(self.cancel_btn)
        # the arm's end, under the sidebar: the shot's range and what the app is doing
        self.foot = QWidget(self.view_l)
        self.foot.setObjectName("stageFoot")
        self.foot.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        fl = self._foot_lay = QHBoxLayout(self.foot)
        fl.setContentsMargins(0, 0, 0, 0)
        fl.setSpacing(_n("space.1"))
        self.range_fields: dict[str, QSpinBox] = {}
        for key, word, tip in (("start", "Start", "The first frame that plays and renders"),
                               ("end", "End", "The last frame that plays and renders")):
            lab = QLabel(word)
            lab.setObjectName("faint")
            lab.setFont(ui_font("size.xs"))
            f = self._frame_box(word, tip)
            f.valueChanged.connect(self._range_typed)
            fl.addWidget(lab)
            fl.addWidget(f)
            self.range_fields[key] = f
        fl.addStretch(1)
        self.cook_label = QLabel("")
        self.cook_label.setObjectName("stageCook")
        self.cook_label.setFont(ui_font("size.xs"))
        self.cook_label.setMinimumWidth(0)
        fl.addWidget(self.cook_label)
        self.side_btn = self._icon_button("outliner", "Hide the sidebar  (N)", "Sidebar")
        self.side_btn.setObjectName("stageSidebarButton")
        self.side_btn.clicked.connect(lambda _=False: self.on_drawer("Side"))
        fl.addWidget(self.side_btn)
        self.sidebar = Sidebar([n for n, (side, _t) in DRAWERS.items() if side == "side"], self.view_l)
        self.side_grip = _SideGrip(self)
        self.low_grips = [_LowGrip(self, i) for i in range(LOW_MOST - 1)]
        self._rise_anim = QVariantAnimation(self)
        self._rise_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._rise_anim.valueChanged.connect(lambda v: self._rise_to(int(v)))

    def _panel_button(self, name: str) -> None:
        """A panel's button on the bottom arm. With Shift it opens beside what is open, as a second half."""
        if QGuiApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier and self.on_split is not None:
            self.on_split(name)
            self.drawer_buttons[name].setChecked(name in self.open)
        else:
            self.on_drawer(name)

    def split_menu(self, name: str) -> QMenu:
        """A panel's Split button: which panel opens beside it."""
        m = QMenu(self.host)
        m.setObjectName("stageSplitMenu")
        for n in low_names():
            if n == name or n == "Pattern" and self.drawer_buttons["Pattern"].isHidden():
                continue
            glyph = ARM_ICONS[n][0] if n in ARM_ICONS else {"Curves": "sharpcurve"}.get(n, "grid")
            a = m.addAction(icon(glyph), panel_word(n), lambda n=n: self.on_split(n) if self.on_split is not None else None)
            a.setToolTip(DRAWERS[n][1])
            a.setEnabled(n not in self.open)
        return m

    def editor_menu(self, name: str) -> QMenu:
        """The menu on an editor's title: what its area shows instead."""
        leaf = self.split.areas.showing(name)
        if leaf is not None:
            return self.split.kind_menu(leaf.id)
        m = QMenu(self.host)
        m.setObjectName("areaKindMenu")
        for n in self.split.kinds():
            a = m.addAction(panel_word(n), lambda n=n: self.on_replace(name, n) if self.on_replace is not None else None)
            a.setCheckable(True)
            a.setChecked(n == name)
        return m

    def _build_hud(self) -> None:
        """What floats in the view with nothing behind it (stage/hud.py)."""
        host = self.host
        self.hud_left = HudRow(host, "hudLeft")
        self.mode_btn = HudButton("Object Mode", "The mode: what the mouse works on  (Tab: Edit mode, Ctrl+Tab: the pie)")
        self.mode_btn.setProperty("arrow", True)
        self.mode_btn.setObjectName("stageModeMenu")
        mm = QMenu(self.mode_btn)
        mm.setToolTipsVisible(True)
        group = QActionGroup(self)
        self.mode_actions: dict[str, QAction] = {}
        for key, word, tip in MODE_ROW:
            a = mm.addAction(word, lambda k=key: self._mode(k))
            a.setCheckable(True)
            a.setToolTip(tip)
            group.addAction(a)
            self.mode_actions[key] = a
        self.mode_actions["object"].setChecked(True)
        mm.aboutToShow.connect(self._modes_can)
        self.mode_btn.setMenu(mm)
        self.hud_left.add(self.mode_btn)
        self.select_buttons: dict[str, HudButton] = {}  # what a click picks in Edit Mode, beside the mode as in Blender
        self.view_menus: dict[str, HudButton] = {}
        self.edit_words: set[str] = set()  # the menus of Edit Mode only
        self.hud_right = HudRow(host, "hudRight")
        self.pivot_btn = HudButton("", "Transform Pivot Point: what the selection turns and scales about", "orientation")
        self.pivot_btn.setAccessibleName("Transform Pivot Point")
        self.pivot_btn.setProperty("arrow", True)
        self.hud_right.add(self.pivot_btn)
        self.show_btn = HudButton("", "What the view shows: grid, handles, bodies, overlays", "overlay")
        self.show_btn.setAccessibleName("Overlays")
        self.hud_right.add(self.show_btn)
        self.hud_right.gap(_n("space.2"))
        self.view_buttons: dict[str, HudButton] = {}
        self._view_at = self.hud_right.lay.count()
        self._light_on = False
        self.on_light: Callable[[], None] | None = None
        self.light_btn = HudButton("Light", "The shot's lighting. Click to pick a preset: portrait, studio, real world, "
                                   "epic, magical", "light_sun")
        self.light_btn.setObjectName("stageLight")
        self.light_btn.clicked.connect(lambda: self.on_light() if self.on_light is not None else None)
        self.light_btn.setVisible(False)
        self.hud_right.add(self.light_btn)
        self.on_heat: Callable[[], None] | None = None
        self.heat_scale = HeatScale(host)
        self.heat_scale.clicked.connect(lambda: self.on_heat() if self.on_heat is not None else None)
        self.heat_scale.setVisible(False)
        self._heat_on = False
        self.axis_ball = AxisBall(host)
        self.nav_buttons: dict[str, HudButton] = {}
        for key, glyph, tip, word in (("zoom", "viewzoom", "Drag to zoom  (wheel)", "Zoom"),
                                      ("pan", "view_pan", "Drag to pan  (right-drag, or Shift+middle-drag)", "Pan"),
                                      ("frame", "zoom_all", "Frame everything  (F)", "Frame All")):
            b = HudButton("", tip, glyph, disc=True, parent=host)
            b.setAccessibleName(word)
            self.nav_buttons[key] = b
        self.view_text = HudText(host)
        self._camera, self._selection, self._mode_words, self._frame = "persp", "", "", 0
        # -- the hint line: what the app just did or what the armed tool wants ------------------------
        self.hint = QWidget(host)
        self.hint.setObjectName("stageHint")
        self.hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.hint.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        hl = QHBoxLayout(self.hint)
        hl.setContentsMargins(0, 0, 0, 0)
        self.hint_label = HudText()
        self.hint_label.setObjectName("stageHintText")
        hl.addWidget(self.hint_label)
        self.hint.hide()
        self._hint_timer = QTimer(self)
        self._hint_timer.setSingleShot(True)
        self._hint_timer.timeout.connect(self._hint_done)
        self._note = ""  # a standing line (what the current view is) that passing messages return to
        self.menu_slide = MenuSlide(self, lambda: list(self.view_menus.values()))
        self.hud = (self.hud_left, self.hud_right, self.axis_ball, *self.nav_buttons.values(), self.view_text)

    def add_view_menu(self, word: str, menu: QMenu, tip: str) -> HudButton:
        """A menu word beside the mode (View, Select, Add, Object)."""
        b = HudButton(word, tip)
        b.setAccessibleName(word)
        b.setMenu(menu)
        self.menu_slide.follow(menu)
        self.hud_left.add(b)
        self.view_menus[word] = b
        self.place()
        return b

    def edit_view_menus(self, menus: dict[str, QMenu], pick: Callable[[str], None]) -> None:
        """Edit Mode's own words in the place of Add and Object; its Select menu takes the place of the other."""
        self._select_menus = (self.view_menus["Select"].menu(), menus["Select"])
        at = self.hud_left.lay.indexOf(self.mode_btn) + 1
        for i, (key, word) in enumerate((("vertex", "Vertex"), ("edge", "Edge"), ("face", "Face"), ("part", "Part"))):
            b = HudButton("", f"{word} Select  ({i + 1})", f"select_{key}", checkable=True)
            b.setAccessibleName(f"{word} Select")
            b.setObjectName("editSelectMode")
            b.clicked.connect(lambda _on=False, key=key: pick(key))
            self.hud_left.lay.insertWidget(at + i, b)
            self.select_buttons[key] = b
        self.menu_slide.follow(menus["Select"])
        for word, menu in menus.items():
            if word != "Select":
                self.add_view_menu(word, menu, f"What you can do in Edit Mode: {word}")
                self.edit_words.add(word)
        self._menus_for_mode()

    def _menus_for_mode(self) -> None:
        if not self.edit_words:
            return
        edit = self.mode == "edit"
        self.view_menus["Select"].setMenu(self._select_menus[edit])
        for word, b in self.view_menus.items():
            b.setVisible(self._menu_fits(word))
        for b in self.select_buttons.values():
            b.setVisible(edit)

    def _menu_fits(self, word: str) -> bool:
        return word in ("View", "Select") or not self.edit_words or (word in self.edit_words) == (self.mode == "edit")

    # -- what the frame shows ------------------------------------------------------------------------
    def _scrub(self, frame: int) -> None:
        if self.on_scrub is not None:
            self.on_scrub(frame)

    @staticmethod
    def _frame_box(word: str, tip: str) -> QSpinBox:
        f = WholeSpinBox()
        f.setObjectName(f"stage{word}")
        f.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        f.setRange(0, 1_000_000)
        f.setKeyboardTracking(False)
        f.setAlignment(Qt.AlignmentFlag.AlignRight)
        f.setFixedWidth(52)
        f.setToolTip(tip)
        f.setAccessibleName(f"{word} frame" if word != "Frame" else "Current frame")
        return f

    def _range_typed(self, _v: int) -> None:
        if self.on_range is not None:
            self.on_range(self.range_fields["start"].value(), self.range_fields["end"].value())

    def _tab(self, group: str) -> None:
        """A workspace tab: the kind of work last done there, else its first one."""
        lead = TAB_LEAD.get(group) or next(v.name for v in VERBS if v.group == group)
        verb = self._last_verb.get(group, lead)
        self.on_verb("Pose" if verb == "Rig" and self.has_person() else verb)  # Rig mode is for hinges between solid parts
        self._light_tab()  # a refused switch keeps the old light

    def add_bar_menus(self, menus: dict[str, QMenu]) -> None:
        """The app's menus as words along the top, as in Blender. A window without the room for them has them under
        the first button, which always holds them all."""
        for i, (word, menu) in enumerate(menus.items()):
            b = StageButton(word, "", kind="slab")
            b.setObjectName(f"stageMenu_{word}")
            b.setAccessibleName(f"{word} Menu")
            b.setProperty("quiet", True)
            b.setMenu(menu)
            b.setPopupMode(StageButton.ToolButtonPopupMode.InstantPopup)
            self.bar_slide.follow(menu)
            self._arm_lay.insertWidget(1 + i, b)
            self.bar_menus[word] = b
        self.place()

    def _more_tabs_menu(self) -> None:
        m = QMenu(self.more_tabs)
        for g, b in self.tab_buttons.items():
            if b.isHidden():
                m.addAction(g, lambda g=g: self._tab(g))
        m.popup(self.more_tabs.mapToGlobal(self.more_tabs.rect().bottomLeft()))

    def _light_tab(self) -> None:
        for g, b in self.tab_buttons.items():
            b.setChecked(g == self.open_group and self._lit is not None)

    _lit: str | None = None

    def set_verb(self, name: str | None) -> None:
        """Light the workspace a verb belongs to and show its neighbours on the leg (None: no light)."""
        for n, b in self.verb_buttons.items():
            b.setChecked(n == name)
        self._lit = name
        v = next((v for v in VERBS if v.name == name), None)
        if v is not None:
            self.open_group = v.group
            self._last_verb[v.group] = v.name
        self._light_tab()
        self.drawer_buttons["Pattern"].setVisible(name == "Dress" or "Pattern" in self.open)
        self.place()

    def set_tools(self, tools: list[LegTool]) -> None:
        """The tool column's icons, top to bottom. Only a different list builds buttons; a new light does not."""
        same = [(t.key, t.word, t.icon, t.tip, t.section) for t in tools]
        if same != [(t.key, t.word, t.icon, t.tip, t.section) for t in self.tools]:
            for b in self.tool_buttons.values():
                b.hide()
                b.deleteLater()
            self.tool_buttons = {}
            for t in tools:
                b = self._icon_button(t.icon, t.tip if t.tip.startswith(t.word) else f"{t.word}: {t.tip}", t.word,
                                      checkable=True)
                b.setObjectName(f"stageTool_{t.key}")
                b.setProperty("tag", "right")
                b.setParent(self.main_l.leg)
                b.clicked.connect(lambda _=False, k=t.key: self._tool(k))
                self.tool_buttons[t.key] = b
            self.tools = list(tools)
            self.place()
        self.tools = list(tools)
        self._light_tools()

    def _light_tools(self) -> None:
        for t in self.tools:
            self.tool_buttons[t.key].setChecked(t.on)

    def _tool(self, key: str) -> None:
        if self.on_tool is not None:
            self.on_tool(key)
        self._light_tools()  # the window says which tool is in hand; a refused or one-shot tool does not latch

    def set_view_modes(self, modes, current: str | None = None) -> None:
        """The view modes, top right: (key, icon name, word, tip) in order (main_window.SHADINGS)."""
        for b in self.view_buttons.values():
            self.hud_right.lay.removeWidget(b)
            b.hide()
            b.deleteLater()
        self.view_buttons = {}
        for i, (key, icon_name, word, tip) in enumerate(modes):
            b = HudButton("", f"{word} view: {tip}  (Z)", icon_name, checkable=True)
            b.setAccessibleName(f"{word} view")
            b.setObjectName("stageViewMode")
            b.clicked.connect(lambda _=False, k=key: self._view_mode(k))
            self.hud_right.lay.insertWidget(self._view_at + i, b)
            self.view_buttons[key] = b
        self.set_view_mode(current)
        self.place()

    def _view_mode(self, key: str) -> None:
        self.set_view_mode(key)
        if self.on_view_mode is not None:
            self.on_view_mode(key)

    def set_view_mode(self, key: str | None) -> None:
        for k, b in self.view_buttons.items():
            b.setChecked(k == key)
        self.place()

    def set_heat_scale(self, word: str, unit: str, rng, shown: bool) -> None:
        """Heatmap's scale, under the view modes: the quantity and its (min, max) for this frame (None: no data)."""
        self.heat_scale.set_scale(word, unit, rng)
        self._heat_on = shown
        if self.heat_scale.isHidden() == shown:
            self.heat_scale.setVisible(shown)
            self.place()

    def set_light(self, label: str, shown: bool) -> None:
        """The lighting preset in use, shown while the view draws the shot's light."""
        self._light_on, label = shown, choice_name(label)
        if self.light_btn.text() != label or self.light_btn.isHidden() == shown:
            self.light_btn.setText(label)
            self.light_btn.setAccessibleName(f"Light: {label}")
            self.light_btn.setVisible(shown)
            self.place()

    def set_camera(self, text: str) -> None:
        """The view's camera (e.g. "persp 33mm")."""
        self._camera = text
        self._say()

    show_name = show_info = show_nav = True  # Preferences > Interface > In the View

    def set_view_extras(self, name: bool, info: bool, nav: bool, ball_px: int) -> None:
        """What the view shows of itself: its name, the frame and selection, the axis ball and its buttons, and the ball's size."""
        self.show_name, self.show_info, self.show_nav = name, info, nav
        self.axis_ball.set_size(ball_px)
        self._say()
        self.place()

    def _say(self) -> None:
        """The view's two or three lines: the view, the frame and what is selected, and the mode's own words."""
        scene = self.scene_label.toolTip()
        lines = [self._camera] if self.show_name else []
        if self.show_info:
            lines.append(f"({self._frame}) {scene}" + (f" | {self._selection[:1].upper()}{self._selection[1:]}" if self._selection else ""))
        if self._mode_words:
            lines.append(self._mode_words[:1].upper() + self._mode_words[1:])
        if self._status_cut:  # too long for its place under the sidebar: the view says it whole
            lines.append(self._status[2])
        text = "\n".join(lines)
        if self.view_text.text() != text:
            self.view_text.setText(text)
            self.view_text.resize(self.view_text.sizeHint())

    def set_drawers(self, open_: set[str]) -> None:
        """Open exactly these drawers (the rest close); only a change moves anything. The sidebar shows while one
        of its pages is among them."""
        self.open = [n for n in DRAWERS if n in open_ and n in self.drawers]
        self._came = [n for n in self._came if n in self.open] + [n for n in self.open if n not in self._came]
        for n, b in self.drawer_buttons.items():
            b.setChecked(n in open_)
        self.drawer_buttons["Pattern"].setVisible(self._lit == "Dress" or "Pattern" in open_)
        page = self.side_page()
        if page is not None and self.sidebar.page not in ("Tool", page) and not (
                page == "Lens" and self.sidebar.page == "Scene"):
            self.sidebar.show_page(page)
        for n, d in self.drawers.items():
            if n not in open_ and isinstance(d, Drawer):  # a bottom one goes at once and the arm's edge comes down
                d.close_(self.animate and self.host.isVisible() and d.side != "bottom")
        self.place(opening=True)

    def side_page(self) -> str | None:
        """The sidebar's open page, or None while the sidebar is hidden."""
        return next((n for n in self.open if DRAWERS[n][0] == "side"), None)

    def set_scene(self, name: str, saved: str, cached: int | None = None, baked: int = 0) -> None:
        if self.scene_label.toolTip() != name:
            self._scene_name = name
            self.scene_label.setText(name)
            self.scene_label.setToolTip(name)
        # ``saved``: "saved", "saving…", "not saved", or "" for a new scene with nothing in it to lose
        c, glyph = state_mark("cooked" if saved == "saved" else "stale")
        self._saved = (f"<span style='color:{c}'>{glyph}</span>" if saved else "", saved)
        self._saved_face()
        self.saved_label.setToolTip({"saved": "Everything is saved", "saving…": "Writing the file"}.get(saved, "Ctrl+S saves"))
        self.saved_label.setAccessibleName(self._saved[1])
        # a bake writes its frames to the cache file, not to the frames cooked here: name both, never one number
        # for two things ("cached to 1" next to "21 frames safe", judges r12)
        text = "no cache" if cached is None else f"cached to {cached}"
        if baked:
            text = f"baked {baked}" if cached is None else f"{text} · baked {baked}"
        self.cache_text = text
        self._cached = cached
        self.ruler.set_range(self.ruler.frame, self.ruler.end, cached)
        self.ruler.setToolTip(f"Drag to scrub; arrow keys step a frame (Shift: ten). {text[0].upper()}{text[1:]}")
        self._say()
        self._replace()

    _saved = ("", "")
    _saved_short = False
    cache_text = ""

    def _saved_face(self) -> None:
        mark, word = self._saved
        text = mark if self._saved_short or not word else f"{mark} {word}"
        # as wide as its longest words, so the tabs beside it never move as it changes
        wide = 16 if self._saved_short else self.saved_label.fontMetrics().horizontalAdvance("◇ not saved") + 12
        if self.saved_label.width() != wide or self.saved_label.minimumWidth() != wide:
            self.saved_label.setFixedWidth(wide)
        if self.saved_label.text() != text:
            self.saved_label.setText(text)

    def set_selection(self, name: str | None, place: tuple[int, int] | None = None) -> None:
        """What is selected, in the view's text; ``place`` (index from 1, count) says where it is in the scene."""
        del place  # the object list shows it
        self._selection = name or ""
        self._say()

    @property
    def selection_text(self) -> str:
        return self._selection

    def _mode(self, key: str) -> None:
        if self.on_mode is not None:
            self.on_mode(key)
        self.mode_actions[self.mode].setChecked(True)  # refused: the old mode keeps its tick

    mode = "object"
    why_not: Callable[[str], str] | None = None  # what a mode needs before it can start ("": nothing)

    def _modes_can(self) -> None:
        for key, _word, tip in MODE_ROW:
            why = self.why_not(key) if self.why_not is not None and key != self.mode else ""
            self.mode_actions[key].setEnabled(not why)
            self.mode_actions[key].setToolTip(why or tip)

    def set_mode(self, mode: str, words: str | None = None) -> None:
        """The mode's name on its menu, and under the view's text what the mode has selected or in hand."""
        self.mode = mode
        self.mode_actions[mode].setChecked(True)
        word = next(w for k, w, _t in MODE_ROW if k == mode)
        self._mode_words = (words or "").split(" · ", 1)[-1] if mode != "object" and words and " · " in words else ""
        self._say()
        if self.mode_btn.text() != word:
            self.mode_btn.setText(word)
            self.mode_btn.setAccessibleName(word)
            self.mode_btn.updateGeometry()
            self._menus_for_mode()
            self.place()

    def set_select_mode(self, key: str) -> None:
        for k, b in self.select_buttons.items():
            b.setChecked(k == key)

    def set_hint(self, text: str, ms: int = 4000) -> None:
        """Show a one-line message above the bottom arm for ms (empty text hides it)."""
        if not text:
            self._hint_timer.stop()
            self._hint_done()
            return
        self.hint_label.setText(text)
        self.hint.show()
        self.place()
        self._hint_timer.start(ms)

    def set_note(self, text: str) -> None:
        """A standing line that stays until cleared (what this view is); passing messages return to it."""
        self._note = text
        if not self._hint_timer.isActive():
            self._hint_done()

    def _hint_done(self) -> None:
        if self._note:
            self.hint_label.setText(self._note)
            self.hint.show()
            self.place()
        else:
            self.hint.hide()

    def set_playing(self, on: bool) -> None:
        if on == self._playing:
            return
        self._playing = on
        self.play_btn.setAccessibleName("Pause" if on else "Play")
        self.play_btn.setIcon(icon("pause" if on else "play", size=18))

    def set_jobs(self, jobs: list) -> None:
        """The Jobs chip: hidden with nothing running, else the one job's line or "N jobs" (stage/jobs.py)."""
        from .jobs import chip_text

        self.jobs = list(jobs)
        text = chip_text(self.jobs)
        changed = self.jobs_btn.text() != text or self.jobs_btn.isHidden() == bool(text)
        if not changed:
            return
        self.jobs_btn.setText(text)
        self.jobs_btn.setToolTip("\n".join(j.text for j in self.jobs) or "Nothing runs in the background")
        self.jobs_btn.setVisible(bool(text))
        self._replace()

    def jobs_menu(self) -> QMenu:
        m = QMenu(self.jobs_btn)
        m.setObjectName("stageJobsMenu")
        if not self.jobs:
            a = m.addAction("Nothing runs in the background")
            a.setEnabled(False)
        for j in self.jobs:
            a = m.addAction(j.text)
            a.setEnabled(False)
            if j.stop is not None:
                m.addAction(f"    Stop {j.kind}", j.stop)
        return m

    def set_cancel(self, on: bool) -> None:
        if self.cancel_btn.isHidden() == on:
            self.cancel_btn.setVisible(on)
            self._replace()

    def set_range(self, start: int, end: int) -> None:
        """The play range, in the Start and End fields (not while one is being typed in)."""
        self._put(self.range_fields["start"], start)
        self._put(self.range_fields["end"], end)

    @staticmethod
    def _put(f: QSpinBox, v: int) -> None:
        if f.value() != v and not f.hasFocus():
            f.blockSignals(True)
            f.setValue(v)
            f.blockSignals(False)

    def set_status(self, state: str, word: str, frame: int, end: int) -> None:
        c, glyph = state_mark(state)
        self._status = (c, glyph, word)
        self._status_face()
        self.set_frame(frame, end)

    def set_frame(self, frame: int, end: int) -> None:
        """The playhead, on the ruler and in the view's text."""
        self.ruler.set_range(frame, end, self._cached)
        self._put(self.frame_field, frame)
        self._frame = frame
        self._say()

    _status = ("", "", "")
    _status_cut = False

    @property
    def status_text(self) -> str:
        """What the app is doing, in full (the label under the sidebar may have to shorten it)."""
        return self._status[2]

    def _status_face(self) -> None:
        c, glyph, word = self._status
        fm = self.cook_label.fontMetrics()
        room = max(40, self._status_room - fm.horizontalAdvance(f"{glyph} ") - 4)
        shown = word
        while fm.horizontalAdvance(shown) > room and " " in shown:  # whole words: "Sharpening…"
            shown = shown.rstrip("…").rpartition(" ")[0] + "…"
        shown = fm.elidedText(shown, Qt.TextElideMode.ElideRight, room)
        self._status_cut = shown != word
        text = f"<span style='color:{c}'>{glyph}</span> {shown}"
        if self.cook_label.text() != text:
            self.cook_label.setText(text)
            self.cook_label.setToolTip(f"{word}. {self.cache_text}")
            self._foot_lay.activate()  # its new width now: the end of a longer word was cut until the next layout
            self.cook_label.setAccessibleName(word)

    _status_room = 120

    # -- placement -----------------------------------------------------------------------------------
    def leg_width(self) -> int:
        """The tool column's width: one icon wide, or two or three when they do not fit the height."""
        return self._leg_cols * LEG_CELL + 2 * PAD if self.leg_on else 0

    _leg_cols = 1
    leg_on = True

    def show_leg(self, on: bool) -> None:
        """T: the tool column folds into the top arm and back."""
        self.leg_on = bool(on)
        self.place()

    def top_y(self) -> int:
        """The first free row under the top arm and the view's own controls (drawers and cards start here)."""
        return MARGIN + _n("l.arm") + MARGIN + MIN_TARGET + 4

    def open_rect(self) -> QRect:
        """The part of the host where the view shows: between the two arms, the window's edge and the sidebar."""
        x, y = MARGIN, MARGIN + _n("l.arm")
        right = self.region().width() - (0 if self.side_on() else MARGIN)
        return QRect(x, y, max(1, right - x), max(1, self.strip_y() - y))

    def _place_rims(self, W: int, H: int) -> None:
        r = self.open_rect()
        x1, y1 = r.x() + r.width(), r.y() + r.height()
        for rim, box in zip(self.rims, ((0, 0, W, r.y()), (0, y1, W, H - y1), (0, r.y(), r.x(), r.height()), (x1, r.y(), W - x1, r.height()))):
            rim.setGeometry(*box)

    def hud_y(self) -> int:
        return MARGIN + _n("l.arm") + 6

    feet: dict[str, int] = {}  # side panel -> px at its foot kept free

    def leg_x(self) -> int:
        """The first column right of the tool column."""
        return MARGIN + self.leg_width() + MARGIN

    def left_x(self) -> int:
        return self.leg_x()

    def right_x(self) -> int:
        """The last free column left of the sidebar (or of a frame pinned beside it)."""
        return self.shot_rect().right() + 1 - MARGIN

    def floor_y(self) -> int:
        """The last free row above the bottom arm, or above a frame pinned over it."""
        r = self.shot_rect().bottom() + 1
        return r - MARGIN if self._pinned_low() else r - MARGIN - _n("l.arm") - MARGIN

    # -- the sidebar ---------------------------------------------------------------------------------------------
    def side_on(self) -> bool:
        return self.side_page() is not None

    def sidebar_width(self) -> int:
        """The sidebar's width while it shows: the user's, or the usual; the shot always keeps half the window."""
        W = self.host.width()
        return max(SIDE_LEAST, min(self.side_w or side_width(W), max(SIDE_LEAST, W // 2)))

    def resize_sidebar(self, px: int | None) -> None:
        self.side_w = None if px is None else int(px)
        if self.side_w is not None:
            self.side_w = self.sidebar_width()
        self.place()

    def region(self) -> QRect:
        """The window less the sidebar: the shot, the drawers and a pinned frame live in here."""
        W, H = self.host.width(), self.host.height()
        return QRect(0, 0, W - (MARGIN + self.sidebar_width() if self.side_on() else 0), H)

    # -- benches: the pinned frame and what the shot keeps -------------------------------------------------------
    def rail_right(self) -> int:
        return MARGIN + self.leg_width()

    # -- the raised bottom arm: its top edge goes up and the bottom panels lie in it -----------------
    _came: list[str] = []  # the open panels, oldest first: the newest of two in the arm is on the right
    low_splits: tuple[float, ...] = ()  # where the panels in the arm part, as shares of its width (none: evenly)

    def strip_y(self) -> int:
        """The top of the bottom arm's strip of buttons: where the panels in the arm end."""
        return self.host.height() - MARGIN - _n("l.arm")

    def low_rect(self) -> QRect:
        """The room for panels in the raised arm (empty: the arm is only its strip)."""
        return QRect(self.low_x(), self.strip_y() - self.low_rise(), self.low_right() - self.low_x(), self.low_rise())

    def low_right(self) -> int:
        """Where the bottom panels end: the sidebar, or the arm's own end while that is hidden."""
        return self.host.width() - MARGIN - (self.sidebar_width() if self.side_on() else 0)

    def low_x(self) -> int:
        """The bottom arm's left end: the window's corner less the margin. Only a tool column too long to end above it
        keeps it out of the corner."""
        return MARGIN if self._leg_clear else self.leg_x()

    _leg_clear = True

    def low_rise(self) -> int:
        """How far the bottom arm's top edge is up: the height of what is open in it."""
        if self._pinned_low():
            lay = self.pin_lay()
            return 0 if lay is None else lay.frame.height()
        names = self._low_open()
        if set(self.full) & set(names):  # the Graph in full view: up to the view's own controls
            return max(_n("size.row") * 4, self.strip_y() - self.top_y())
        return self._low_height(names) if names else 0

    def _low_open(self) -> list[str]:
        """The open bottom panels that no pinned frame holds, left to right."""
        held = self.held_names()
        names = [n for n in self.open if DRAWERS[n][0] == "bottom" and n not in held]
        full = [n for n in names if n in self.full]
        return full or sorted(names, key=lambda n: (n not in SHELF, self._came.index(n) if n in self._came else 0))

    def split_low(self, name: str) -> None:
        """Put a panel beside the pinned bottom frame's: a group of its own, or a tab of the last when the arm is full."""
        b = self.bench
        for g in b.groups:
            if name in g and len(g) > 1:
                g.remove(name)
        b.active = [a if a in g else g[0] for a, g in zip(b.active, b.groups)]
        if name in b.pinned():
            return
        n = len(b.groups)
        if n < self.low_most():
            b.groups.append([name])
            b.active.append(name)
            b.splits = [s * n / (n + 1) for s in (*b.splits, 1.0)]
        else:
            b.groups[-1].append(name)
            b.active[-1] = name
        self.bench_changed()

    def _pinned_low(self) -> bool:
        return self.bench.edge == "bottom" and self.pin_lay() is not None

    def pin_lay(self) -> PinLayout | None:
        """The pinned frame's layout, or None when nothing is pinned or the window is too narrow to pin."""
        b = self.bench
        if b.edge is None or not b.groups or not can_pin(self.host.width()) or self.full:
            return None  # Full view: the graph takes the window
        r = self.region()
        # the frame stands on the bottom arm: the L stays one piece from the window's corner
        if b.edge == "bottom":  # flush with the arm and the sidebar, as every panel that comes out of the L
            lay = pin_layout(self.low_right() + MARGIN, r.height() - _n("l.arm"), b.edge, b.share, self.low_x() - MARGIN,
                             tuple(b.splits))
            return replace(lay, shot=lay.shot.intersected(r))
        return pin_layout(r.width(), r.height() - _n("l.arm") - MARGIN, b.edge, b.share, self.rail_right(), tuple(b.splits))

    def shot_rect(self) -> QRect:
        """What the shot keeps: the window less the sidebar, less a pinned frame (floating cards live in here, and
        the camera frames the subject in it)."""
        lay = self.pin_lay()
        if lay is None:
            return self.region()
        r = QRect(lay.shot)
        if self.bench.edge == "right":
            r.setHeight(self.region().height())
        return r

    def header_floor(self) -> int:
        """Where the view's own controls end, so that handles don't cross their words."""
        return self.hud_y() + MIN_TARGET

    def picture_rect(self) -> QRect:
        """The part of the view nothing covers, where a camera's picture is framed: under the view's controls, beside the
        axis ball, over an open bottom panel."""
        top = self.header_floor() + 6
        return QRect(self.leg_x() + 6, top, self.right_x() - self.axis_ball.width() - 8 - self.leg_x() - 6, self.free_floor() - 6 - top)

    def shot_size(self) -> tuple[int, int]:
        r = self.shot_rect()
        return r.width(), r.height()

    @staticmethod
    def drawer_of(name: str) -> str:
        """The drawer that shows a tab: Find is the Lens card's Scene page."""
        return "Lens" if name == "Find" else name

    def pinned_names(self) -> set[str]:
        """Drawers held by the pinned frame (shown or behind a tab), when it is pinned."""
        return {self.drawer_of(n) for n in self.bench.pinned()} if self.pin_lay() is not None else set()

    def held_names(self) -> set[str]:
        """The panels that have a place of their own: in the pinned frame, or in an area of the view."""
        return self.pinned_names() | self.split.names()

    def set_bench(self, bench: Bench) -> None:
        """Put a verb's arrangement up (switching verbs): MainWindow opens its panels with set_drawers."""
        self.bench = bench
        self.place()

    def bench_changed(self) -> None:
        if self.on_bench is not None:
            self.on_bench(self.bench)
        self.place()

    def show_tab(self, group: int, name: str) -> None:
        b = self.bench
        if 0 <= group < len(b.groups) and name in b.groups[group]:
            while len(b.active) < len(b.groups):
                b.active.append(b.groups[len(b.active)][0])
            b.active[group] = name
            if self.on_tab is not None:
                self.on_tab(name)
            self.bench_changed()

    def pin_to(self, edge: str) -> None:
        """Pin the frame (or the open floating panels, when nothing is pinned yet) to an edge."""
        b = self.bench
        if not b.groups:
            # (a sidebar page stays in the sidebar: a frame holds drawers only)
            names = [n for n in getattr(self, "open", []) if isinstance(self.drawers.get(n), Drawer) and n != "Map"]
            if not names:
                return
            b.groups, b.active, b.splits = [names], [names[0]], []
            b.floating = [n for n in b.floating if n not in names]
        if b.edge != edge:
            from .bench import PIN_DEFAULT

            b.share = PIN_DEFAULT[edge]
        b.edge = edge
        self.bench_changed()

    def unpin(self) -> None:
        """Float: the frame's shown panels become floating cards again."""
        b = self.bench
        shown, sides = [], set()
        for a in b.active:  # one floating drawer per side: the first group's panel wins its side
            n = self.drawer_of(a)
            if n in DRAWERS and drawer_slot(n) not in sides:
                sides.add(drawer_slot(n))
                shown.append(n)
        b.edge, b.groups, b.active, b.splits = None, [], [], []
        b.floating = list(dict.fromkeys([*b.floating, *shown]))
        self.bench_changed()

    def close_pinned(self) -> None:
        b = self.bench
        b.edge, b.groups, b.active, b.splits = None, [], [], []
        self.bench_changed()

    def drop_pinned(self, name: str) -> None:
        """A pinned panel was closed (its toolbar button): it leaves its group; an empty frame unpins."""
        b = self.bench
        for gi, g in enumerate(list(b.groups)):
            for n in list(g):
                if self.drawer_of(n) == name:
                    g.remove(n)
        keep = [i for i, g in enumerate(b.groups) if g]
        b.groups = [b.groups[i] for i in keep]
        b.active = [b.active[i] if i < len(b.active) and b.active[i] in b.groups[k] else b.groups[k][0]
                    for k, i in enumerate(keep)]
        b.splits = b.splits[: max(0, len(b.groups) - 1)]
        if not b.groups:
            b.edge = None
        self.bench_changed()

    def drag_share(self, px: int | None) -> None:
        """The frame's inner edge moved to ``px`` wide (right) or high (bottom); None: its usual size."""
        from .bench import PIN_DEFAULT

        b = self.bench
        if b.edge is None:
            return
        W, H = self.host.width(), self.host.height()
        want = PIN_DEFAULT[b.edge] if px is None else px / max(1, W if b.edge == "right" else H)
        b.share = clamp_share(b.edge, want, W, H)
        self.place()

    def drag_split(self, i: int, moved: float, start: int) -> None:
        lay = self.pin_lay()
        b = self.bench
        if lay is None or i >= len(b.splits):
            return
        f = lay.frame
        at = start + moved
        frac = (at - f.left()) / max(1, f.width()) if b.edge == "bottom" else (at - f.top()) / max(1, f.height())
        b.splits[i] = max(0.15, min(0.85, frac))
        self.place()

    def view_shift_px(self) -> tuple[int, int]:
        """Screen px the framed subject moves by: into the middle of what the shot keeps (a pinned frame), and up
        above a floating bottom drawer."""
        if not self.split.whole():
            return 0, 0  # nothing covers a view that has an area of its own
        dx, dy = view_shift(QRect(0, 0, self.host.width(), self.host.height()), self.shot_rect())
        return dx, dy - self.lift_px()

    def slots(self) -> dict[str, QRect]:
        """Where each open drawer sits: fixed slots from the viewport size and which drawers are open.

        A bottom drawer lies in the bottom arm, whose top edge is up for it (owner, 2026-12-25): from the window's left
        corner to the sidebar, so the settings stay in reach while it is used. Untouched it keeps the centre third
        clear; its top edge drags it taller. Two share the room, with a line between them to drag."""
        row = _n("size.row")
        top, left, right, floor = self.top_y(), self.left_x(), self.right_x(), self.floor_y()
        out: dict[str, QRect] = {}
        lay = self.pin_lay()
        held = self.pinned_names()
        if lay is not None:  # the frame's groups: each shows its active tab's drawer, inset from its edge
            inset = _n("space.1")
            for g, a, r in zip(self.bench.groups, self.bench.active, lay.groups):
                n = self.drawer_of(a if a in g else g[0])
                if n in self.drawers:
                    out[n] = r.adjusted(inset, -TAB_H, -inset, -inset)  # its tools share the row of tabs
        out |= {n: r for n, r in self.split.editor_rects().items() if n in self.drawers and n in self.open}
        held |= self.split.names()
        open_ = [n for n in getattr(self, "open", []) if n not in held]
        bottom: QRect | None = None
        low_ones = self._low_open()
        if low_ones:
            bottom = self.low_rect()
            at = bottom.left()
            for n, share in zip(low_ones, (*self.low_shares(len(low_ones)), 1.0)):
                end = bottom.left() + round(bottom.width() * share)
                out[n] = QRect(at, bottom.top(), end - at, bottom.height())
                at = end
        for n in open_:
            side = DRAWERS[n][0]
            if side in ("left", "right"):
                w = self.drawer_width(n, open_)
                x = left if side == "left" else right - w
                low = floor
                if bottom is not None and x < bottom.right() + MARGIN and x + w + MARGIN > bottom.left():
                    low = bottom.top() - MARGIN
                h = max(row * 4, low - top - self.feet.get(n, 0))
                fit = self.drawers[n].fit_height()
                if fit is not None:  # a card as tall as its content, never taller than the side allows
                    h = min(h, max(row * 3, fit))
                out[n] = QRect(x, top, w, h)
        return out

    def low_shares(self, n: int) -> list[float]:
        """Where ``n`` panels in the arm part: the user's shares, each panel keeping room to work in."""
        least = min(0.8 / n, LOW_LEAST / max(1, self.low_right() - self.low_x()))
        got = self.low_splits if len(self.low_splits) == n - 1 else tuple((i + 1) / n for i in range(n - 1))
        out: list[float] = []
        for i, s in enumerate(got):
            out.append(max((out[-1] if out else 0.0) + least, min(1.0 - least * (n - 1 - i), s)))
        return out

    def low_most(self) -> int:
        """How many panels fit side by side in the arm."""
        return max(2, min(LOW_MOST, (self.low_right() - self.low_x()) // LOW_LEAST))

    def _low_height(self, names) -> int:
        """The height of the open bottom drawers: what the tallest of them asks for, or what the user dragged."""
        H, top, floor, row = self.region().height(), self.top_y(), self.strip_y(), _n("size.row")

        def usual(n: str) -> int:
            # the Timeline is a strip that the Dope Sheet (a posed character's keys) grows by its rows
            if n in DRAWER_TALL:
                return max(200, int(H * DRAWER_TALL[n]))
            extra = int(getattr(self, "timeline_extra", 0))
            h = 168 + extra if n == "Timeline" else max(200, int(H * 0.3))
            return min(h, int(H * DRAWER_MAX))

        mid = centre_third(self.shot_rect().width(), H)
        if self.low_height is None:
            h = min(max(usual(n) for n in names), floor - (mid.bottom() + 1))  # untouched, the centre stays clear
        else:
            h = min(self.low_height, floor - top - VIEW_LEAST)
        return max(h, min(row * 3, floor - top - row * 2))  # a tiny window still shows a ruler and a track

    def lift_px(self) -> int:
        """How far the shot moves up for the open bottom drawer: the free view above it keeps the subject centred."""
        held = self.pinned_names()
        if held and self._pinned_low() or not self._low_open():
            return 0
        return max(0, (self.shot_rect().height() - self.low_rect().top()) // 2)

    def free_floor(self) -> int:
        """The last free row above the bottom arm, or above the open bottom drawer."""
        return self.low_rect().top() - MARGIN if self._low_open() else self.floor_y()

    def _lift_step(self, opening: bool) -> None:
        self._sync_lift(opening and self.animate and self.host.isVisible())

    def _sync_lift(self, animate: bool) -> None:
        """Move the shot only when the sidebar or a bottom drawer opens, closes or swaps; never on a resize or a growing strip."""
        held = self.held_names()
        now = next((n for n in getattr(self, "open", []) if DRAWERS[n][0] == "bottom" and n not in held), None)
        lay = self.pin_lay()
        # a pinned frame re-frames whenever what the shot keeps changes (pin, unpin, drag, a window resize)
        key = (now, self.sidebar_width() if self.side_on() else 0, None if lay is None else lay.shot.getRect(), self.split.whole())
        if key == self._shift_key:
            return
        self._shift_key = key
        self._lift_for = now
        if self.on_view_lift is not None:
            dx, dy = self.view_shift_px()
            self.on_view_lift((dx, dy) if dx or dy else 0, animate)

    def _usual_width(self, n: str) -> int:
        """A side panel's width when the user has not dragged it: it stops short of the centre third, down to 200 px
        on a very small window."""
        W, H = self.shot_size()
        mid = centre_third(W, H)
        w = max(240, min(320, int(W * 0.24)))
        room = mid.left() - MARGIN - self.left_x()
        return max(200, min(w, room))

    def drawer_width(self, n: str, open_=None) -> int:
        """A side drawer's width: the user's (its grip) or the usual one, always leaving the other side's
        drawer and a strip of the shot in view."""
        open_ = getattr(self, "open", []) if open_ is None else open_
        other = [o for o in open_ if o != n and DRAWERS[o][0] in ("left", "right") and DRAWERS[o][0] != DRAWERS[n][0]]
        room = self.right_x() - self.left_x() - sum(self.widths.get(o, self._usual_width(o)) + MARGIN
                                                    for o in other) - 160
        w = self.widths.get(n, self._usual_width(n))
        return max(200, min(w, room))

    def drawer_resized(self) -> None:
        """A drag of a drawer's edge ended: the subject goes to the middle of the view that is left."""
        self._shift_key = None
        self._sync_lift(self.animate and self.host.isVisible())

    def resize_drawer(self, n: str, width: int | None) -> None:
        """The grip moved (None: back to the usual size). The bottom drawers share one height, as one area does."""
        if DRAWERS[n][0] == "bottom":
            self.low_height = None if width is None else max(_n("size.row") * 3, int(width))
            self.place()
            if self.low_height is not None and n in self.drawers:
                self.low_height = self.drawers[n].target.height()  # what fits, so a later drag starts from what is seen
            return
        if width is None:
            self.widths.pop(n, None)
        else:
            self.widths[n] = int(width)
            self.widths[n] = self.drawer_width(n)  # store what fits, so a later drag starts from what is seen
        self.place()

    def _place_main(self, W: int, H: int) -> None:
        """Shape the top-left L: the arm runs to the sidebar, the leg is as long as its icons."""
        arm_h, cut = _n("l.arm"), PAD
        self._leg_icons()
        leg_w = self._leg_cols * LEG_CELL + 2 * PAD
        width = W - 2 * MARGIN
        arm_w = width - leg_w // 2 - cut
        self._fit_arm(arm_w)
        lh = arm_h + 2 * PAD + self._leg_h + cut if self.leg_on else arm_h + 1
        self.main_l.shape_to(width, lh, arm_h, leg_w)
        self.main_l.move(MARGIN, MARGIN)
        self.main_l.arm.setGeometry(PAD + 4, PAD, width - 2 * PAD - 4 - cut // 2, arm_h - 2 * PAD)
        self.main_l.leg.setGeometry(PAD, arm_h + PAD, leg_w - 2 * PAD, self._leg_h)
        self.main_l.leg.setVisible(self.leg_on)
        self._arm_lay.activate()  # its buttons take their places now, not on a later turn of the event loop

    def _fit_arm(self, room: int) -> None:
        """Whole words always: short of room the menus go under the first button, the saved word to its mark, the
        scene name shortens, the workspaces stand closer together, and last those that do not fit move into More
        (the lit one stays)."""
        tabs = list(self.tab_buttons.items())
        fm = self.scene_label.fontMetrics()

        def need() -> int:
            self._arm_lay.invalidate()
            return max(self._arm_lay.sizeHint().width(), self._arm_lay.minimumSize().width()) + 4

        def name(px: int) -> None:
            full = self.scene_label.toolTip()
            text = fm.elidedText(full, Qt.TextElideMode.ElideRight, px)
            if self.scene_label.text() != text:
                self.scene_label.setText(text)

        def close(on: bool) -> None:
            for _g, b in tabs:
                if bool(b.property("dense")) != on:
                    b.setProperty("dense", on)
                    b.updateGeometry()

        close(False)
        for _g, b in tabs:
            b.setVisible(True)
        self.more_tabs.setVisible(False)
        self.scene_label.setVisible(True)
        for words, short, px in ((True, False, 220), (True, True, 220), (False, False, 220), (False, True, 220), (False, True, 90), (False, True, 0)):
            for b in self.bar_menus.values():
                b.setVisible(words)
            self._saved_short = short
            self._saved_face()
            name(max(px, 1))
            self.scene_label.setVisible(px > 0)
            if need() <= room:
                return
        close(True)
        if need() <= room:
            return
        self.more_tabs.setVisible(True)
        for g, b in reversed(tabs):
            if g == self.open_group:
                continue
            b.setVisible(False)
            if need() <= room:
                return

    def _leg_icons(self) -> list[QWidget]:
        """Lay the leg's icons out: this workspace's kinds of work, a rule, the tools with a rule between sections;
        in one column, or as many as the height needs. For a raised bottom arm the column goes two wide, as Blender's does in
        a low view; one that would need more keeps its length and the arm starts beside it."""
        members = [v.name for v in VERBS if v.group == self.open_group]
        kinds = members if len(members) > 1 else []
        for n, b in self.verb_buttons.items():
            b.setVisible(n in kinds)
        blocks: list[list[QWidget]] = [[self.verb_buttons[n] for n in kinds]] if kinds else []
        last = None
        for t in self.tools:
            if t.section != last:
                blocks.append([])
                last = t.section
            blocks[-1].append(self.tool_buttons[t.key])
        room = self.strip_y() - 2 * MARGIN - _n("l.arm") - 2 * PAD - PAD
        step = LEG_CELL + 2

        def height(cols: int) -> int:
            return sum(-(-len(b) // cols) * step for b in blocks) + LEG_RULE * max(0, len(blocks) - 1)

        cols = 1
        while height(cols) > room and cols < 4:
            cols += 1
        wide = cols
        while height(wide) > room - self.low_rise() and wide < max(LEG_WRAP, cols):
            wide += 1
        self._leg_clear = not self.leg_on or height(wide) <= room - self.low_rise()
        if self._leg_clear:
            cols = wide
        self._leg_cols = cols
        for r in self._rules:
            r.hide()
        while len(self._rules) < len(blocks) - 1:
            r = QWidget(self.main_l.leg)
            r.setStyleSheet(f"background: {TOKENS['panel.edge']};")
            self._rules.append(r)
        y, out = 0, []
        for bi, block in enumerate(blocks):
            if bi:
                r = self._rules[bi - 1]
                r.setGeometry(4, y + LEG_RULE // 2 - 1, cols * LEG_CELL - 8, 1)
                r.show()
                y += LEG_RULE
            for i, b in enumerate(block):
                b.setGeometry(i % cols * LEG_CELL, y + i // cols * step, LEG_CELL, LEG_CELL)
                b.show()
                out.append(b)
            y += -(-len(block) // cols) * step
        self._leg_h = max(y, LEG_CELL)
        return out

    _leg_h = 0

    def _place_view(self, W: int, H: int) -> None:
        """Shape the bottom-right L: the arm along the bottom, thickening into the sidebar up the right edge. Hidden,
        only the arm's own thickness is left, with the button that brings the sidebar back."""
        arm_h, cut = _n("l.arm"), PAD
        on = self.side_on()
        side = self.sidebar_width()
        start = self.low_x()  # almost into the corner: the tool column ends above it
        foot_w = side - 2 * PAD if on else 250
        if W > 1100:  # a wide font: the foot reaches past the sidebar before the status loses its shortest words
            fm = self.cook_label.fontMetrics()
            foot_w = max(foot_w, self._foot_need() + fm.horizontalAdvance("■ Not simulated yet") + PAD + 8)
        vw = W - MARGIN - start
        self._status_room = foot_w - PAD - self._foot_need()  # (the foot is that much narrower)
        self._status_face()
        self._foot_w = foot_w
        self.view_l.leg.hide()  # the sidebar and the foot are laid straight on the L
        self._shape_view(self._rise)
        vh = H - 2 * MARGIN
        self.sidebar.setVisible(on)
        if on:
            top = PAD + 4
            self.sidebar.setGeometry(vw - side + PAD + 2, top, side - 2 * PAD - 4, vh - arm_h - top)
            self.sidebar.lay_tools()
        self.side_grip.setVisible(on)
        if on:
            self.side_grip.setGeometry(self.view_l.x() + vw - side - 3, MARGIN + cut, 7,
                                       max(1, vh - arm_h - self.low_rise() - 2 * cut))
        self.side_btn.setIcon(icon("outliner", size=18))
        self.side_btn.setToolTip("Hide the sidebar  (N)" if on else "Show the sidebar: objects and their settings  (N)")

    _rise = 0  # px the arm's top edge is up right now (on its way to low_rise() while a panel opens)
    _foot_w = 250

    def _shape_view(self, rise: int) -> None:
        """The bottom-right L with its arm ``rise`` px taller than the strip; the strip itself never moves."""
        W, H = self.host.width(), self.host.height()
        strip, cut, on, side = _n("l.arm"), PAD, self.side_on(), self.sidebar_width()
        start = self.low_x()
        vw, arm_h = W - MARGIN - start, strip + rise
        vh = H - 2 * MARGIN if on else arm_h + 1
        self.view_l.rule = strip if rise > 0 else 0
        self.view_l.shape_to(vw, vh, arm_h, side if on else min(side, vw // 2))
        self.view_l.move(start, H - MARGIN - vh)
        foot_w = self._foot_w
        self.view_l.arm.setGeometry(cut + PAD, vh - strip + PAD, vw - foot_w - cut - 4 * PAD, strip - 2 * PAD)
        self.foot.setGeometry(vw - foot_w - PAD, vh - strip + PAD, foot_w - PAD, strip - 2 * PAD)

    def _set_rise(self, animate: bool) -> None:
        """Bring the arm's top edge to the height of what is open: at once, or running there with the panels in it."""
        to, an = self.low_rise(), self._rise_anim
        if an.state() == QVariantAnimation.State.Running:
            if an.endValue() == to and not animate:
                self._rise_to(self._rise)  # something else moved: the edge keeps running
                return
            an.stop()
        if not animate or to == self._rise:
            self._rise_to(to)
            return
        an.setDuration(_n("motion.drawer"))
        an.setStartValue(self._rise)
        an.setEndValue(to)
        an.start()

    def _rise_to(self, px: int) -> None:
        """The arm's edge is ``px`` up: the panels in it stand at that edge and end at the strip."""
        self._rise = px
        self._shape_view(px)
        top, full = self.strip_y() - px, px == self.low_rise()
        panels = [self.drawers[n] for n in self._low_open() if n in self.drawers]
        for w in (*panels, *self.low_grips):
            t = w.target
            w.move(t.x(), top)
            if full:
                w.clearMask()
            else:
                w.setMask(QRegion(0, 0, t.width(), max(1, px)))

    def _foot_need(self) -> int:
        """What the foot's fields take, the status aside."""
        lay = self._foot_lay
        w = 0
        for i in range(lay.count()):
            item: Any = lay.itemAt(i)
            c = item.widget()
            if c is not None and c is not self.cook_label:
                w += c.sizeHint().width() if c.minimumWidth() == 0 else max(c.minimumWidth(), 1)
                w += lay.spacing()
        return w + 8

    def _place_hud(self) -> None:
        """The bare controls: along the top of what the shot keeps. Short of room the menu words go (the menu button
        holds them all); the mode and the view modes always stay."""
        x0, x1, y = self.leg_x() + 6, self.right_x(), self.hud_y()  # clear of the L's inner corner
        area = self.split.main_rect()
        if area is not None:  # the main view has an area: its header lies along that
            if area.isEmpty():
                for w in (*self.hud, self.heat_scale):
                    w.hide()
                return
            x0, x1, y = area.left() + 6, area.right() - 4, area.top() + 3
        for w in (self.hud_left, self.hud_right):
            w.show()
        for word, b in self.view_menus.items():
            b.setVisible(self._menu_fits(word))

        def size(row: HudRow) -> int:
            row.lay.invalidate()
            w = row.lay.sizeHint().width()
            row.resize(w, MIN_TARGET)
            return w

        left, right = size(self.hud_left), size(self.hud_right)
        for b in reversed([b for word, b in self.view_menus.items() if self._menu_fits(word)]):
            if left + right + 16 <= x1 - x0:
                break
            b.setVisible(False)
            left = size(self.hud_left)
        self.hud_left.move(x0, y)
        self.hud_right.move(x1 - right, y)
        self.view_text.resize(self.view_text.sizeHint())
        self.view_text.move(x0 + 5, y + MIN_TARGET + 2)
        left_card = any(DRAWERS[n][0] == "left" for n in self.open) or bool(self.full)
        self.view_text.setVisible(not left_card and bool(self.view_text.text()))
        yy = y + MIN_TARGET + 4
        if self._heat_on:
            self.heat_scale.resize(self.heat_scale.sizeHint())
            self.heat_scale.move(x1 - self.heat_scale.width(), yy)
            yy += self.heat_scale.height()
        card = max(0, self.corner_card)  # the map in the corner: the axis ball moves under it
        yy += card + (MARGIN if card else 0)
        floor = self.free_floor() if area is None else area.bottom() - 6
        nav = self.show_nav and not self.full and yy + self.axis_ball.height() <= floor
        self.axis_ball.setVisible(nav)
        self.axis_ball.move(x1 - self.axis_ball.width(), yy)
        yy += self.axis_ball.height() + 6
        for b in self.nav_buttons.values():
            b.resize(MIN_TARGET, MIN_TARGET)
            b.move(x1 - self.axis_ball.width() // 2 - MIN_TARGET // 2, yy)
            b.setVisible(nav and yy + MIN_TARGET <= floor)
            yy += MIN_TARGET + 6

    corner_card = 0  # px of height a card takes in the view's top right corner (MainWindow sets it)

    def _layout_key(self) -> tuple:
        lays = (self._arm_lay, self._bottom_lay)
        return (self.host.width(), self.host.height(), tuple(lay.sizeHint().toTuple() for lay in lays),
                self._bottom_lay.minimumSize().width(), self.hint.isVisible(), self.hint_label.text(), self._light_on,
                self.scene_label.toolTip(), tuple(self.open), int(getattr(self, "timeline_extra", 0)),
                tuple(self.drawers[n].fit_height() for n in self.open), self.bench.to_json(), self.corner_card, self.split.areas.to_json(), self.split.full)

    def _replace(self) -> None:
        """Re-place only when something that sizes a part changed (status text changes every frame)."""
        if getattr(self, "_placed_key", None) != self._layout_key():
            self.place()

    _built = False  # every part is made: place() may lay them out

    def place(self, opening: bool = False) -> None:
        if not self._built:
            return
        W, H = self.host.width(), self.host.height()
        self.compact = W < COMPACT_W
        self.frame_field.setVisible(not self.compact)
        lay = self.pin_lay()
        if self.on_pin_state is not None and self.bench.edge is not None:
            self.on_pin_state(lay is not None)
        self._place_main(self.region().width(), H)
        lay = self.pin_lay()  # the leg may have changed its columns
        self._place_view(W, H)
        self._place_rims(W, H)
        held = self.pinned_names()
        inside = self.split.names()
        for n, d in self.drawers.items():
            if isinstance(d, Drawer):
                d.set_pinned(n in held and n not in inside)
                d.set_area(n in inside)
        if lay is not None:
            self.pin_frame.set_groups(self.bench.groups, self.bench.active)
            self.pin_frame.place_in(lay, str(self.bench.edge))
        else:
            self.pin_frame.hide()
        slots = self.slots()
        shot = self.shot_rect()
        view = self.split.main_rect()  # with the shot split, the line stays inside the view it speaks of
        if view is None or view.isEmpty():
            view = QRect(self.left_x(), 0, self.right_x() - self.left_x(), 0)
        self.hint.resize(min(self.hint_label.sizeHint().width(), max(120, view.width() - 12)), self.hint_label.sizeHint().height())
        middle = shot.width() // 2 if self.split.main_rect() is None else view.center().x()
        hint_x, hint_y = max(view.left(), middle - self.hint.width() // 2), self.free_floor() - self.hint.height()
        low = next(((n, r) for n, r in slots.items() if DRAWERS[n][0] == "bottom" and n not in held | inside), None)
        if low is not None:  # in an open bottom panel's title row, between its title and its buttons, when it fits there
            free = self.drawers[low[0]].title_room(low[1].width())
            if self.hint.width() <= free.width():
                hint_x = low[1].left() + free.left() + (free.width() - self.hint.width()) // 2
                hint_y = low[1].top() + max(0, (_n("size.row") + 8 - self.hint.height()) // 2)
        self.hint.move(hint_x, hint_y)
        running = opening and self.animate and self.host.isVisible()
        for n, r in slots.items():
            in_l = DRAWERS[n][0] == "bottom"  # a panel in the arm comes up with the arm's edge, not by itself
            self.drawers[n].open_at(r, animate=running and not in_l)
            if n in held and n not in inside:
                self.pin_frame.share_row(self.drawers[n])
        for n in (held | inside | set(self.open)) - set(slots):  # behind another tab, or behind a full view
            if isinstance(self.drawers.get(n), Drawer):
                self.drawers[n].close_(False)
        lows = self._low_open()
        for g, name in zip(self.low_grips, (*lows[1:], *[None] * LOW_MOST)):
            r = slots.get(name) if name is not None else None
            g.target = QRect() if r is None else QRect(r.left() - 3, r.top(), 7, r.height())
            g.setVisible(r is not None)
            g.setGeometry(g.target)
        for n in low_names():
            if n in self.split_btns:
                self.split_btns[n].setVisible(n not in inside and not self.full and len(self.bench.groups if n in held else lows) < self.low_most())
        # Only an opening panel runs up. Closing, and a pinned frame, are there at once: on a busy machine (a workspace
        # setting itself up) the raised panel stood empty for seconds.
        self._set_rise(running and bool(lows) and self.low_rise() > self._rise)
        self._place_hud()
        self.split.place()
        # the panels lie in the L, so over its face
        self.split.raise_()
        for w in (*self.hud, self.heat_scale, *self.parts, self.pin_frame,
                  *(d for d in self.drawers.values() if isinstance(d, Drawer)), *self.low_grips, self.side_grip, self.hint):
            w.raise_()
        self.split.raise_handles()
        self._chain_focus()
        # the lift belongs to a view that fills the window: off before the views part, on after they are one again
        for step in (self.split.tell_views, self._lift_step) if self.split.whole() else (self._lift_step, self.split.tell_views):
            step(opening)
        self._placed_key = self._layout_key()
        if self.on_place is not None:
            self.on_place()

    def focus_order(self) -> list[QWidget]:
        """Tab order: the top arm, the tool column, the view's own controls, the bottom arm, then the sidebar's
        tabs. Only what is shown takes part."""
        arm = [self.menu_btn, *self.bar_menus.values(), *self.tab_buttons.values(), self.more_tabs, self.undo_btn, self.redo_btn, self.search_btn]
        leg = [*self.verb_buttons.values(), *self.tool_buttons.values()]
        view = [self.mode_btn, *self.select_buttons.values(), *self.view_menus.values(), self.pivot_btn, self.show_btn, *self.view_buttons.values(), self.light_btn,
                self.heat_scale, *self.nav_buttons.values()]
        bottom = [*self.drawer_buttons.values(), *self.transport.values(), self.ruler, self.jobs_btn, self.cancel_btn,
                  *self.range_fields.values(), self.side_btn]
        side = list(self.sidebar.tabs.values()) if self.side_on() else []
        return [w for w in (*arm, *leg, *view, *bottom, *side) if not w.isHidden()]

    def _chain_focus(self) -> None:
        order = self.focus_order()
        for a, b in zip(order, order[1:]):
            QWidget.setTabOrder(a, b)

    def show(self, on: bool = True) -> None:
        for w in (*self.parts, *self.hud):
            w.setVisible(on)
        if not on:
            self.hint.hide()
            self.heat_scale.hide()
            self.side_grip.hide()
            self._note = ""
            for g in self.low_grips:
                g.hide()
            for d in self.drawers.values():
                if isinstance(d, Drawer):
                    d.close_(False)
            self.pin_frame.hide()
            self.open = []
            for b in self.drawer_buttons.values():
                b.setChecked(False)
            self._sync_lift(False)  # leaving the Stage gives the shot back where it was
        if on:
            self.place()

    def eventFilter(self, obj, event) -> bool:
        if obj is self.host and event.type() == QEvent.Resize:
            self.place()
            if self.on_width is not None:
                self.on_width()
        return False


class _Rim(QWidget):
    """The window's own ground between the bars and its edge."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("rim")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), colour(str(TOKENS["bg.app"])))
        p.end()


class _SideGrip(QWidget):
    """The sidebar's inner edge: drag to make it wider or narrower, double-click for the usual width."""

    def __init__(self, chrome: StageChrome):
        super().__init__(chrome.host)
        self.setObjectName("stageSideGrip")
        self.chrome = chrome
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setToolTip("Drag to resize the sidebar; double-click for its usual width")
        self._drag: tuple[float, int] | None = None

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.LeftButton:
            self._drag = (e.globalPosition().x(), self.chrome.sidebar_width())

    def mouseMoveEvent(self, e) -> None:
        if self._drag is not None:
            self.chrome.resize_sidebar(self._drag[1] - int(e.globalPosition().x() - self._drag[0]))

    def mouseReleaseEvent(self, _e) -> None:
        if self._drag is not None:
            self._drag = None
            self.chrome.bench_changed()

    def mouseDoubleClickEvent(self, _e) -> None:
        self.chrome.resize_sidebar(None)


class _LowGrip(QWidget):
    """The line between two panels in the bottom arm: drag to share the room, double-click for even halves."""

    def __init__(self, chrome: StageChrome, i: int):
        super().__init__(chrome.host)
        self.setObjectName("stageLowGrip")
        self.chrome, self.i = chrome, i
        self.target = QRect()
        self.setCursor(Qt.CursorShape.SplitHCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setToolTip("Drag to give one panel more room; double-click for even halves")
        self._down = False
        self.hide()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.fillRect(3, PAD, 1, self.height() - 2 * PAD, colour(str(TOKENS["flat.rule"])))
        p.end()

    def mousePressEvent(self, e) -> None:
        self._down = e.button() == Qt.MouseButton.LeftButton

    def mouseMoveEvent(self, e) -> None:
        if self._down:
            room = self.chrome.low_rect()
            n = len(self.chrome._low_open())
            shares = self.chrome.low_shares(n)
            shares[self.i] = (self.x() + e.position().x() - room.left()) / max(1, room.width())
            self.chrome.low_splits = tuple(shares)
            self.chrome.low_splits = tuple(self.chrome.low_shares(n))
            self.chrome.place()

    def mouseReleaseEvent(self, _e) -> None:
        self._down = False

    def mouseDoubleClickEvent(self, _e) -> None:
        self.chrome.low_splits = ()
        self.chrome.place()
