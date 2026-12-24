# SPDX-License-Identifier: GPL-3.0-or-later
"""The Stage frame laid over the shot (Gamma bible "Layout"): two pieces of glass shaped like an L.

The main L sits top left: its arm is the toolbar (menus, scene, Add, Undo, Redo, Search, the drawers), its leg the
verbs with sideways labels. Its mirror sits bottom right: the arm shows the view (camera, selection, cook state,
cache, a mini scrub ruler, frame, Play), the leg the view modes. The view itself has no frame. Below 1400 px wide
both legs fold to icons; each icon keeps its name as a tooltip and says it on keyboard focus.

The frame only shows and asks; MainWindow owns what happens (StageChrome takes callbacks). Slots never change
job and never move when the selection changes: each part is placed from the viewport's size alone.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import (
    QEasingCurve,
    QEvent,
    QObject,
    QPoint,
    QPropertyAnimation,
    QRect,
    Qt,
    QTimer,
)
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMenu, QSizePolicy, QVBoxLayout, QWidget

from ..theme import TOKENS
from ..icons import icon
from .gamma_style import caps_font
from .components import GlassFrame, GlassL, HeatScale, MiniRuler, SideLabel, StageButton, state_mark, ui_font
from .bench import Bench, PinLayout, can_pin, clamp_share, pin_layout, view_shift
from .glass import Backdrop
from .selection import centre_third


@dataclass(frozen=True)
class Verb:
    name: str
    workspace: (
        str | None
    )  # the workspace it opens today; None = not built yet (the rail says so, honestly)
    tip: str
    drawers: tuple[str, ...] = ()  # the drawers the verb opens: its tools, docked at the edges
    group: str = "BUILD"  # the rail group it sits in (bible v3: BUILD, CHARACTER, MOTION, WORLD, SHOT)
    mode: str | None = None  # the object mode it puts the view in (Sculpt, Rig); None leaves Object mode


# The verbs in their fixed order, in five rail groups (bible v3, "Rail"). A verb whose tools are not built yet
# stays on the rail with a one-line reason: the lit verb is always true. Several verbs share a workspace and differ
# by their mode and their bench (stage/bench.py).
VERBS: tuple[Verb, ...] = (
    Verb("Model", "Layout", "Build the scene: Add puts objects in; select one to see its settings (Lens)"),
    Verb("Sculpt", "Layout", "Sculpt mode: brushes on any field, tissues on a Character Body  (F radius, Shift+F "
                             "strength, Ctrl inverts, Shift smooths)", mode="sculpt"),
    Verb("Paint", "Layout", "Paint mode: brushes, layers, folders and smart materials on any field  (E eraser, "
                            "I pick colour, F radius, X mirror)", mode="paint"),
    Verb("Dress", "Cloth", "The pattern window: draw panels, sew seams, pick fabrics", ("Pattern",), "CHARACTER"),
    Verb("Groom", "Groom", "Groom hair and fur: brushes on the shelf, drag on the skin. Shift smooths, Ctrl inverts",
         group="CHARACTER"),
    Verb("Rig", "Layout", "Rig mode: hinges, pistons and gears on the parts; drag to pose, I to key, P for physical",
         group="CHARACTER", mode="rig"),
    Verb("Flesh", "Layout", "Give a character real muscle, fat and skin: set up, look under the skin, test the hard "
                            "poses, bake", ("Flesh",), "CHARACTER"),
    Verb("Animate", "Animate", "Pose characters on the body and edit their keys in the Dope Sheet (Timeline)",
         ("Timeline",), "MOTION"),
    Verb("Simulate", "FX", "Solvers and the node network (Graph); a selected node's settings show in the Lens",
         ("Graph",), "MOTION"),
    Verb("Terrain", "Layout", "The terrain bench: a big shot, the map card (plan, side, height, flow) and the "
                              "terrain Graph with its Build panel", ("Graph",), "WORLD"),
    Verb("Layout", "Layout", "Lay out a big set: the Scene list pinned beside the shot, the map a key away (Ctrl+M)",
         group="WORLD"),
    Verb("Light", "Layout", "Light the shot: presets (studio, real world, epic, magical), lamps, sky and exposure "
                            "in the Lighting card; Lit or Rendered shows it", ("Lighting",), "SHOT"),
    Verb("Render", "Review", "Watch the shot in the film look, with the Timeline and the render settings",
         ("Timeline",), "SHOT"),
)
GROUPS = ("BUILD", "CHARACTER", "MOTION", "WORLD", "SHOT")
GROUP_ICONS = {"BUILD": "mesh_cube", "CHARACTER": "outliner_ob_armature", "MOTION": "keyframe_hlt",
               "WORLD": "scene_data", "SHOT": "render_still"}

# Drawers: name -> (side, what it holds). Their keys are rows in keymap.py. Find is not a card of its own but the
# Lens card's Scene page (owner, panels round 2026-12-13: no card in the corner); the Lens shows while something is
# selected. Verbs no longer open either: selection does.
DRAWERS = {
    "Find": ("lens", "Every object in the scene: the Lens card's Scene page"),
    "Pattern": ("left", "The 2D pattern window: panels, seams and fabrics"),
    "Lens": ("right", "The selected thing's settings"),
    "Timeline": ("bottom", "Frames, keys and playback; a selected character's keys in the Dope Sheet"),
    "Graph": ("bottom", "The node network"),
    "Map": ("left", "The scene map: every object around you from above, the side or in 3D  (Ctrl+M)"),
    "Library": ("left", "Everything reusable with its picture: objects, materials, lighting, effects, scenes  (Ctrl+Shift+L)"),
    "Spreadsheet": ("bottom", "The selected node's points, primitives and attributes as a table"),
    "Curves": ("bottom", "Animation curves of the selected object's keyed values"),
    "Agent": ("right", "What agents did on this scene, one undoable row per script"),
    "Render": ("right", "The scene's render settings: size, samples, light paths, colour and output"),
    "Build": ("right", "The terrain's build and export: tile size, near detail, Build into a field model, Export"),
    "Lighting": ("right", "The shot's light: presets, lamps, sky or HDRI, sweep and exposure"),
    "Cameras": ("right", "The shot's cameras: ready shots, lenses, rigs, shake, cuts, takes, guides and the views beside this one"),
    "Flesh": ("right", "Simulated muscle, fat and skin of the selected character: set-up, layers, feel and test poses"),
}

# panels with no button of their own on the toolbar arm: they open as tabs of a pinned frame (benches), from the
# Window menu or the palette (the arm has no room left at 1366)
TAB_DRAWERS = ("Spreadsheet", "Curves", "Agent", "Render", "Build", "Lighting", "Cameras", "Flesh")

# drawers whose button sits on the bottom arm, not in the top strip: the Map, beside the camera readout (it is
# about where the camera is in the scene; the top arm has no room left at 1366)
ARM_DRAWERS = ("Map", "Library")


def _n(key: str) -> int:
    """A size token as an int (TOKENS holds strings and numbers)."""
    return int(TOKENS[key])


MARGIN = 8  # px between a frame part and the window edge (4 px grid)
DRAWER_MAX = 0.25  # a bottom drawer is at most a quarter of the window's height (bible "Timeline drawer")
COMPACT_W = 1400  # below this width the legs fold to icons (bible "1366 x 768"; the mockup's rule)
PAD = 6  # px from the L's outline to its controls: the rim (3 px) and a little air

# leg icons at small widths (Blender's GPL set, icons.py); every icon button keeps its word as its name
VERB_ICONS = {"Model": "mesh_cube", "Sculpt": "sculptmode_hlt", "Dress": "mod_cloth", "Groom": "outliner_data_curve",
              "Rig": "armature_data", "Animate": "keyframe_hlt", "Simulate": "physics", "Paint": "tpaint_hlt",
              "Light": "radiobut_on", "Render": "render_animation", "Terrain": "mesh_grid", "Layout": "outliner",
              "Flesh": "mod_simpledeform"}


def _strip(lay: QHBoxLayout, buttons: list) -> None:
    """Join buttons into one strip (glass-look judges: a bar of identical separate chips reads as a web page):
    one outline, one top-left cut, hairline dividers; each keeps its own 32 px target and latch. The buttons go
    straight into ``lay`` (spacing 0, gaps added by the caller), so a short arm squeezes every button alike."""
    for i, b in enumerate(buttons):
        b.setProperty("seg", "first" if i == 0 else ("last" if i == len(buttons) - 1 else "mid"))
        lay.addWidget(b)


def _divider() -> QWidget:
    """A 1 px glass tick between groups in a bar (file and edit | scene | history | search | drawers)."""
    d = QWidget()
    d.setObjectName("stageDivider")
    d.setFixedSize(1, _n("size.row") - 8)
    d.setStyleSheet(f"background: {TOKENS['rim.outer.shade']};")
    return d


class Drawer(GlassFrame):
    """A drawer: frosted glass in a fixed slot over the shot (design bible "Timeline drawer and panels").

    It holds an existing panel (the outliner, the properties, the timeline, the node network), has a title, a
    close button and a mono footer caption, and slides in from its edge when it opens. Side drawers (Find, Lens,
    Pattern) are cards floating at the sides; a bottom drawer (Timeline, Graph) grows upward from the bottom arm.
    None auto-hides or moves at rest.
    """

    def __init__(
        self, name: str, side: str, host: QWidget, on_close: Callable[[], None]
    ):
        super().__init__("drawer", host, trim=True)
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
        self.title = QLabel(name)
        self.title.setObjectName("drawerTitle")
        tf = caps_font(ui_font("size.sm", bold=True))  # a header in tracked capitals, like the leg words (v3)
        self.title.setFont(tf)
        head.addWidget(self.title)
        head.addStretch(1)
        self.close_btn = StageButton("×", f"Close {name}")
        self.close_btn.setProperty("bare", True)  # a quiet glyph, not a boxed web-modal "x" (glass-look judges)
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
        # the edge is the drawer's own margin, so no extra child widget sits over the glass
        self.on_resize: Callable[[int | None], None] | None = None  # set by StageChrome for side drawers
        self.resizable = side in ("left", "right")
        # a side card shrinks to what it holds (owner, phase 4: an empty Lens was a tall empty slab): fit() gives
        # the body's content height in px; None = take the whole side
        self.fit: Callable[[], int] | None = None
        self._drag: tuple[float, int] | None = None
        if self.resizable:
            self.setMouseTracking(True)
        self.hide()

    GRIP = 8  # px of the inner edge that resize the drawer

    def on_grip(self, x: float) -> bool:
        if not self.resizable:
            return False
        return x >= self.width() - self.GRIP if self.side == "left" else x <= self.GRIP

    def mouseMoveEvent(self, e):
        x = e.position().x()
        if self._drag is not None and self.on_resize is not None:
            dx = e.globalPosition().x() - self._drag[0]
            self.on_resize(self._drag[1] + int(dx if self.side == "left" else -dx))
            return
        if self.on_grip(x):
            self.setCursor(Qt.SizeHorCursor)
            self.setToolTip(f"Drag to resize {self.name}; double-click for its usual width")
        else:
            self.unsetCursor()
            self.setToolTip("")
        super().mouseMoveEvent(e)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.on_grip(e.position().x()):
            self._drag = (e.globalPosition().x(), self.width())
            return
        super().mousePressEvent(e)

    def mouseReleaseEvent(self, e):
        if self._drag is not None:
            self._drag = None
            return
        super().mouseReleaseEvent(e)

    def mouseDoubleClickEvent(self, e):
        if self.on_grip(e.position().x()) and self.on_resize is not None:
            self.on_resize(None)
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
            w.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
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
        self.caption.setText(text.upper())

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

    pinned = False  # inside a pinned frame: the frame draws the glass and the tabs name it

    def set_pinned(self, on: bool) -> None:
        """In a pinned frame the drawer is a page of it: no glass of its own, no title (its tab says it), no close
        (the frame's menu closes); its tool buttons stay in its head row."""
        on = bool(on)
        if on == self.pinned:
            return
        self.pinned = on
        self.title.setVisible(not on)
        self.close_btn.setVisible(not on)
        self.resizable = (not on) and self.side in ("left", "right")
        self.update()

    def paintEvent(self, _event) -> None:
        if self.pinned:  # the frame behind it is the glass
            return
        super().paintEvent(_event)


class PinFrame(GlassFrame):
    """The one glass frame a bench pins to the right or bottom edge (bible v3, section 2).

    It holds one or more groups (stacked when pinned right, in a row when pinned bottom), each with a row of tabs
    naming its panels; the panels themselves are the drawers, placed by StageChrome inside each group. One "..."
    menu per frame (Float, Pin right, Pin bottom, Window, Close): no pin/window/close buttons per panel (judges).
    Its inner edge drags to resize the frame, and a hairline between two groups drags to move the split."""

    GRIP = 8

    def __init__(self, host: QWidget, chrome: StageChrome):
        super().__init__("drawer", host, trim=True)
        self.setObjectName("stagePinFrame")
        self.chrome = chrome
        self.lay: PinLayout | None = None
        self.edge = "right"
        self.tabs: list[list[StageButton]] = []
        self.more = StageButton("⋯", "This frame: float it, pin it to the other edge, send it to a window or close it")
        self.more.setObjectName("stagePinMore")
        self.more.setAccessibleName("Frame menu")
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
            x = tr.left() - o.x() + pad + _n("chamfer") * (gi == 0)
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
            m.addAction("Send to a window", lambda: send(ch.bench.pinned()))
        m.addSeparator()
        m.addAction("Close", ch.close_pinned)
        return m

    # -- painting: one glass slab, hairlines between groups and under each tab row -------------------------------
    def paintEvent(self, _event) -> None:
        super().paintEvent(_event)
        if self.lay is None:
            return
        from PySide6.QtGui import QPainter

        from .glass import colour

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


# tab words where the drawer's name is not what the boards print (Find is the Scene page)
TAB_WORDS = {"Find": "Scene"}


MODE_ROW = (
    ("object", "Object", "Object mode: pick, place and move whole objects  (Tab: Edit mode, Ctrl+Tab: the mode pie)"),
    ("edit", "Edit", "Edit mode: faces, edges, corners and parts of a field model  (Tab)"),
    ("sculpt", "Sculpt", "Sculpt mode: brushes on any field, tissues on a Character Body  (F radius, Shift+F strength, "
                         "Ctrl inverts, Shift smooths)"),
    ("paint", "Paint", "Paint mode: brushes, layers, folders and smart materials on any field  (E eraser, I pick "
                       "colour, F radius, X mirror)"),
    ("rig", "Rig", "Rig mode: hinges, pistons and gears on the parts; drag to pose, I to key, P for physical"),
    ("curve", "Curve", "Curve mode: click points of a Field Spline, drag points and handles; E extrude, C close"),
    ("retopo", "Retopo", "Retopo mode: four clicks on the surface make a quad; R relax, M mirror, U UV layout"),
    ("land", "Land", "Land mode: paint and draw on your own maps, terrain masks and splines, right on the ground"),
)


class StageChrome(QObject):
    """The frame parts, as children of the viewport, placed on every resize."""

    SEARCH_W = 150  # the search field's width on the arm (it folds to an icon when the arm is tight)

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
        self.on_place: Callable[[], None] | None = None  # called after the parts move (others dodge them)
        self.on_scrub: Callable[[int], None] | None = None  # the mini ruler moved the playhead
        self.on_view_mode: Callable[[str], None] | None = None  # a view-mode button on the right leg
        # a bottom drawer opened or closed: lift the shot by this many px (0: back), animated or not (bible:
        # the view shifts up as the drawer opens and returns when it closes; the camera moves at no other time)
        self.on_view_lift: Callable[[int | tuple[int, int], bool], None] | None = None
        self._lift_for: str | None = None  # the bottom drawer the current lift was made for
        self.compact = False  # legs as icons (below COMPACT_W)
        self.groups_short = False  # short of height: the folded group buttons as icons, the open group in words
        self.full: set[str] = set()  # drawers in full view (the Graph: the stage is the network, N3)
        self._wide_need = 0  # arm width with full words, measured while not tight
        self.tight = False  # the toolbar arm drops words for icons (very narrow windows, 200 % zoom)
        self._words: dict[StageButton, tuple[str, str | None]] = {}  # leg button -> (word, icon) for folding
        # -- the main L: toolbar arm and verb leg ----------------------------------------------------
        self.main_l = GlassL("tl", host)
        self.main_l.setObjectName("stageMainL")
        al = self._arm_lay = QHBoxLayout(self.main_l.arm)
        al.setContentsMargins(0, 0, 0, 0)
        al.setSpacing(0)  # joined strips touch; the gaps between groups are added below
        gap = _n("space.1")
        self.menu_btn = StageButton("☰", "Menus", kind="slab")
        self.menu_btn.setAccessibleName("Menus")
        if menu is not None:
            self.menu_btn.setMenu(menu)
            self.menu_btn.setPopupMode(StageButton.ToolButtonPopupMode.InstantPopup)
        al.addWidget(self.menu_btn)
        al.addSpacing(gap)
        self.scene_label = QLabel("")
        self.scene_label.setObjectName("stageScene")
        self.scene_label.setFont(ui_font("size.md", bold=True))
        self.scene_label.setContentsMargins(_n("space.2"), 0, 0, 0)
        al.addWidget(self.scene_label)
        al.addSpacing(gap)
        self.saved_label = QLabel("")
        self.saved_label.setObjectName("stageSaved")
        self.saved_label.setFont(ui_font("size.xs"))
        al.addWidget(self.saved_label)
        al.addSpacing(gap)
        al.addWidget(_divider())
        al.addSpacing(gap)
        # the modes (hands-on modelling): one latched segment row; Tab toggles Edit, Ctrl+Tab is the pie
        self.on_mode: Callable[[str], None] | None = None
        self.mode_buttons: dict[str, StageButton] = {}
        for key, word, tip in MODE_ROW:
            b = StageButton(word, tip, checkable=True, kind="slab")
            b.setObjectName(f"stageMode_{key}")
            b.setAccessibleName(f"{word} mode")
            b.clicked.connect(lambda _=False, k=key: self._mode(k))
            self.mode_buttons[key] = b
        _strip(al, list(self.mode_buttons.values()))
        al.addSpacing(gap)
        self.mode_buttons["object"].setChecked(True)
        al.addWidget(_divider())
        self.add_btn = StageButton("Add", "Add an object to the shot  (Shift+A: this menu at the mouse)", kind="slab")
        self.add_btn.setPopupMode(StageButton.ToolButtonPopupMode.InstantPopup)
        self.add_btn.setProperty("primary", True)  # the bar's one filled action
        self.undo_btn = StageButton("Undo", "Undo  (Ctrl+Z)", kind="slab")
        self.redo_btn = StageButton("Redo", "Redo  (Ctrl+Shift+Z)", kind="slab")
        al.addSpacing(gap)
        _strip(al, [self.add_btn, self.undo_btn, self.redo_btn])
        al.addSpacing(gap)
        self.search_btn = StageButton("Search", "Search objects and commands  (Ctrl+K)", kind="slab")
        self.search_btn.hint = "Ctrl K"
        self.search_btn.setProperty("field", True)  # it opens the search box: drawn as the field it opens (v3)
        self.search_btn.setProperty("caps", False)
        self.search_btn.setMinimumWidth(self.SEARCH_W)
        self.search_btn.clicked.connect(on_search)
        al.addWidget(self.search_btn)
        al.addSpacing(gap)
        al.addWidget(_divider())
        al.addSpacing(gap)
        self.drawer_buttons: dict[str, StageButton] = {}
        for name, (_side, tip) in DRAWERS.items():
            if name in ARM_DRAWERS or name in TAB_DRAWERS:
                continue
            b = StageButton(name, tip, checkable=True, kind="slab")
            b.clicked.connect(lambda _=False, n=name: self.on_drawer(n))
            self.drawer_buttons[name] = b
        _strip(al, list(self.drawer_buttons.values()))
        self._arm_icons = {self.undo_btn: ("Undo", "loop_back"), self.redo_btn: ("Redo", "loop_forwards"),
                           self.search_btn: ("Search", "viewzoom")}
        ll = self._leg_lay = QVBoxLayout(self.main_l.leg)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(_n("space.1"))
        self.verb_buttons: dict[str, StageButton] = {}
        # the rail's groups (bible v3): one group open at a time shows its verbs; a folded group is one button with
        # its name, as readable as a verb, that opens it (the open group is the lit verb's unless the user opened one)
        self.group_buttons: dict[str, StageButton] = {}
        self.open_group: str = VERBS[0].group
        for g in GROUPS:
            members = [v.name for v in VERBS if v.group == g]
            gb = StageButton(f"{g.capitalize()} ◂", f"{g.capitalize()}: " + ", ".join(members) + ". Click to show them",
                             kind="slab")
            gb.setObjectName(f"stageGroup_{g}")
            gb.setAccessibleName(f"{g.capitalize()} verbs")
            gb.setProperty("lead", True)
            gb.clicked.connect(lambda _=False, grp=g: self.set_open_group(grp))
            self.group_buttons[g] = gb
            self._words[gb] = (f"{g.capitalize()} ◂", GROUP_ICONS.get(g))
        for v in VERBS:  # fixed order; sideways words, icons below COMPACT_W
            if v.name == next(u.name for u in VERBS if u.group == v.group):
                ll.addWidget(self.group_buttons[v.group])
            b = StageButton(v.name, v.tip, checkable=v.workspace is not None, kind="slab")
            b.setAccessibleName(v.name)
            b.setProperty("lead", True)
            if v.workspace is None:  # still being built: stays clickable and says so (never a dead control)
                b.ready = False
            b.clicked.connect(lambda _=False, n=v.name: self._verb(n))
            ll.addWidget(b)
            self.verb_buttons[v.name] = b
            self._words[b] = (v.name, VERB_ICONS.get(v.name))
        # the verbs still being built fold away behind one quiet button, so the leg shows the tools you can use
        # today; unfolded they come back in their fixed places (the order never changes)
        soon = [v.name for v in VERBS if v.workspace is None]
        self.more_btn = StageButton(f"{len(soon)} more", "Still being built: " + ", ".join(soon)
                                    + ". Click to show them on the bar", checkable=True, kind="slab")
        self.more_btn.setObjectName("stageMore")
        self.more_btn.setAccessibleName("More verbs")
        self.more_btn.setProperty("lead", True)
        self.more_btn.clicked.connect(lambda on: self.show_soon(on))
        self.more_btn.setVisible(bool(soon))
        ll.addWidget(self.more_btn)
        self._words[self.more_btn] = (self.more_btn.text(), "options")
        # folded, the leg still names what is coming (sideways, faint), so nobody has to open it to find out
        self.soon_label = SideLabel(" · ".join(soon))
        self.soon_label.setObjectName("stageSoon")
        ll.addWidget(self.soon_label, 0, Qt.AlignmentFlag.AlignHCenter)
        # the foot of the leg: the verb's last-used tool, latched while its tools fly out beside the verb (panels
        # round: "what my hand will do" reads without opening anything); a click shows or hides the tools
        self.on_tools: Callable[[], None] | None = None
        self.tool_btn = StageButton("Tools", "The verb's tools. Click to show or hide them beside the verb",
                                    checkable=True, kind="slab")
        self.tool_btn.setObjectName("stageTool")
        self.tool_btn.setAccessibleName("Tools")
        self.tool_btn.setProperty("lead", True)
        self.tool_btn.clicked.connect(lambda _=False: self.on_tools() if self.on_tools is not None else None)
        self.tool_btn.setVisible(False)
        ll.addWidget(self.tool_btn)
        self._words[self.tool_btn] = ("Tools", "tool_settings")
        # -- the mirrored L: view-info arm and view-mode leg -------------------------------------------
        self.view_l = GlassL("br", host)
        self.view_l.setObjectName("stageViewL")
        bl = self._bottom_lay = QHBoxLayout(self.view_l.arm)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(_n("space.2"))
        self.map_btn = StageButton("Map", "The scene map: every object around you  (Ctrl+M). A small one in the "
                                   "shot's corner: Shift+M", checkable=True)
        self.map_btn.setObjectName("stageMap")
        self.map_btn.clicked.connect(lambda: self.on_drawer("Map"))
        bl.addWidget(self.map_btn)
        self.library_btn = StageButton("Library", "Objects, materials, lighting, effects and scenes to drag into the "
                                       "shot, and your own saved ones  (Ctrl+Shift+L)", checkable=True)
        self.library_btn.setObjectName("stageLibrary")
        self.library_btn.clicked.connect(lambda: self.on_drawer("Library"))
        self.library_btn.setAccessibleName("Library")
        self._library_shown: bool | None = None
        self._library_face(False)
        bl.addWidget(self.library_btn)
        self.cam_label = QLabel("")
        self.cam_label.setObjectName("stageCam")
        self.cam_label.setFont(ui_font("size.xs", mono=True))
        bl.addWidget(self.cam_label)
        # the mode word (Edit · 3 faces of hull): only outside Object mode, so the arm says which mode you are in
        self.mode_label = QLabel("")
        self.mode_label.setObjectName("stageModeWord")
        self.mode_label.setFont(ui_font("size.sm", bold=True))
        self.mode_label.setVisible(False)
        bl.addWidget(self.mode_label)
        self.chip = StageButton("Nothing selected", "The selection. Click to open it in the Lens")
        self.chip.setProperty("caps", False)  # it shows names: they keep their own case
        self.chip.setObjectName("stageSelection")
        self.chip.setMaximumWidth(240)
        self._chip_full = "Nothing selected"  # the chip may show it shortened when the arm is short of room
        self.chip.clicked.connect(lambda _=False: on_select_chip())
        # walk the scene one object at a time without a list open (panels round, Ingrid); the chip says where
        self.on_walk: Callable[[int], None] | None = None
        self.prev_btn = StageButton("‹", "Select the previous object  (the chip opens it in the Lens)")
        self.next_btn = StageButton("›", "Select the next object")
        for b, step in ((self.prev_btn, -1), (self.next_btn, 1)):
            b.setAccessibleName("Previous object" if step < 0 else "Next object")
            b.clicked.connect(lambda _=False, d=step: self.on_walk(d) if self.on_walk is not None else None)
        bl.addWidget(self.prev_btn)
        bl.addWidget(self.chip)
        bl.addWidget(self.next_btn)
        bl.addWidget(_divider())
        self.cook_label = QLabel("")
        self.cook_label.setObjectName("stageCook")
        self.cook_label.setFont(ui_font("size.xs"))
        bl.addWidget(self.cook_label)
        self.cache_label = QLabel("")
        self.cache_label.setObjectName("stageCache")
        self.cache_label.setFont(ui_font("size.xs", mono=True))
        bl.addWidget(self.cache_label)
        # Heatmap's scale: only while that view mode is on; a click picks the quantity (on_heat)
        self.on_heat = None
        self.heat_scale = HeatScale()
        self.heat_scale.clicked.connect(lambda: self.on_heat is not None and self.on_heat())
        self.heat_scale.setVisible(False)
        bl.addWidget(self.heat_scale)
        # the shot's light: only while Lit or Rendered shows it; a click picks a lighting preset (on_light)
        self.on_light = None
        self.light_btn = StageButton("Light", "The shot's lighting. Click to pick a preset: portrait, studio, "
                                     "real world, epic, magical")
        self.light_btn.setObjectName("stageLight")
        self._light_on = False  # the view draws the shot's light (_place_view shows the button, room allowing)
        self._light_full = "Light"  # its whole text; a short arm shows only "Light" (_place_view)
        self.light_btn.clicked.connect(lambda: self.on_light is not None and self.on_light())
        self.light_btn.setVisible(False)
        bl.addWidget(self.light_btn)
        self.ruler = MiniRuler()
        self.ruler.scrubbed.connect(self._scrub)
        bl.addWidget(self.ruler, 1)
        # latched while the Timeline drawer is open (bible); the frame number itself never leaves the arm
        self.frame_btn = StageButton("", "The current frame. Click to open or close the Timeline", checkable=True)
        self.frame_btn.setObjectName("stageFrame")
        self._frames = (0, 0)
        self._frame_short = False
        self.frame_btn.setFont(ui_font("size.sm", mono=True))
        self.frame_btn.clicked.connect(lambda: self.on_drawer("Timeline"))
        bl.addWidget(self.frame_btn)
        # Jobs: what runs in the background (cooks, bakes, renders, wedges, agent scripts); hidden while idle
        self.jobs_btn = StageButton("", "What runs in the background. Click for the list; each row can be stopped")
        self.jobs_btn.setObjectName("stageJobs")
        self.jobs_btn.setProperty("caps", False)
        self.jobs_btn.setMaximumWidth(260)
        self.jobs_btn.setVisible(False)
        self.jobs_btn.clicked.connect(lambda _=False: self.jobs_menu().popup(
            self.jobs_btn.mapToGlobal(self.jobs_btn.rect().topLeft())))
        self.jobs: list = []
        bl.addWidget(self.jobs_btn)
        self.cancel_btn = StageButton("Cancel", "Stop cooking; the frames done so far are kept  (Esc)")
        self.cancel_btn.setObjectName("stageCancel")
        self.cancel_btn.setVisible(False)  # only while a cook runs
        bl.addWidget(self.cancel_btn)
        self.play_btn = StageButton("Play", "Play or pause the shot  (Space)")
        self.play_btn.setObjectName("stagePlay")
        self._playing = False
        self._play_icon_only = False
        bl.addWidget(self.play_btn)
        self._view_lay = QVBoxLayout(self.view_l.leg)
        self._view_lay.setContentsMargins(0, 0, 0, 0)
        self._view_lay.setSpacing(_n("space.1"))
        self.view_buttons: dict[str, StageButton] = {}
        # the leg's overflow: when the leg would run into the main L (200 % zoom on 1366 x 768), the modes that do not
        # fit move into this button's menu; the latched mode always stays on the leg
        self.view_more = StageButton("More", "More view modes  (Z)")
        self.view_more.setObjectName("stageViewMore")
        self.view_more.setAccessibleName("More view modes")
        self.view_more.clicked.connect(self._view_more_menu)
        self.view_more.setVisible(False)
        self._view_lay.addWidget(self.view_more)
        self._words[self.view_more] = ("More", "options")
        # -- the hint line: what the app just did or what the armed tool wants ------------------------
        self.hint = GlassFrame("chrome", host)
        self.hint.setObjectName("stageHint")
        hl = QHBoxLayout(self.hint)
        hl.setContentsMargins(_n("space.3"), 0, _n("space.3"), 0)
        self.hint_label = QLabel("")
        self.hint_label.setObjectName("stageHintText")
        self.hint_label.setFont(ui_font("size.sm"))
        hl.addWidget(self.hint_label)
        self.hint.hide()
        self._hint_timer = QTimer(self)
        self._hint_timer.setSingleShot(True)
        self._hint_timer.timeout.connect(self._hint_done)
        self._note = ""  # a standing line (what the current view is) that passing messages return to
        self.drawers: dict[str, Drawer] = {
            name: Drawer(name, side, host, lambda n=name: self.on_drawer(n))
            for name, (side, _tip) in DRAWERS.items() if side != "lens"
        }
        self.widths: dict[str, int] = {}  # side drawers the user resized (their grip): name -> width
        for name, d in self.drawers.items():
            if d.resizable:
                d.on_resize = lambda w, n=name: self.resize_drawer(n, w)
        self.drawers["Graph"].adapt = False  # nodes carry their own solid bodies: the shot shows through fully
        self.animate = True  # drawers slide on open and close (off: Reduce motion, tests that need geometry now)
        self.parts = (self.main_l, self.view_l)
        # benches (bible v3): the verb's arrangement; a pinned frame takes one edge and the shot keeps the rest
        self.bench = Bench()
        self.pin_frame = PinFrame(host, self)
        self.on_bench: Callable[[Bench], None] | None = None  # the user changed the bench (pin, tab, size, close)
        self.on_tab: Callable[[str], None] | None = None  # a tab was picked (the Lens card's Scene page: "Find")
        self.on_window: Callable[[list[str]], None] | None = None  # "Send to a window" (set when it is available)
        self._shift_key: tuple | None = None
        self.on_pin_state: Callable[[bool], None] | None = None  # the window crossed the pinning width
        # real frost: every pane shows the blurred shot behind it (refreshed when the viewport draws)
        self.backdrop = Backdrop(host)
        for w in (self.main_l, self.view_l, self.hint, self.pin_frame, *self.drawers.values()):
            w.backdrop = self.backdrop
            self.backdrop.panels.append(w)
        for w in self.parts:
            w.setFocusPolicy(Qt.NoFocus)
        self._cached: int | None = None
        self.set_camera("persp")
        self.show_soon(False)
        self.set_scene("Untitled", saved=True)
        self.set_status("cooked", "Ready", 0, 0)
        host.installEventFilter(self)
        self.place()

    # -- what the frame shows ------------------------------------------------------------------------
    def _verb(self, name: str) -> None:
        self.on_verb(name)

    def _scrub(self, frame: int) -> None:
        if self.on_scrub is not None:
            self.on_scrub(frame)

    def set_verb(self, name: str | None) -> None:
        """Light one verb (the one the open tools belong to), or none; its group opens."""
        for n, b in self.verb_buttons.items():
            b.setChecked(n == name)
        v = next((v for v in VERBS if v.name == name), None)
        if v is not None and v.group != self.open_group and getattr(self, "_lit", None) != name:
            self.set_open_group(v.group)
        self._lit = name

    def set_open_group(self, group: str) -> None:
        """Open one rail group (its verbs show) and fold the others to their one button."""
        self.open_group = group
        self._show_groups()
        self.place()

    def _show_groups(self) -> None:
        soon = self.more_btn.isChecked()
        for g, gb in self.group_buttons.items():
            gb.setVisible(g != self.open_group)
        for v in VERBS:
            b = self.verb_buttons[v.name]
            b.setVisible(v.group == self.open_group and (b.ready or soon))

    def set_view_modes(self, modes, current: str | None = None) -> None:
        """The right leg's view modes: (key, icon name, word, tip) in order (main_window.SHADINGS); ``current`` is
        latched."""
        for b in self.view_buttons.values():
            self._view_lay.removeWidget(b)
            self._words.pop(b, None)
            b.deleteLater()
        self.view_buttons = {}
        for key, icon_name, word, tip in modes:
            b = StageButton(word, f"{word} view  (Z): {tip}", checkable=True)
            b.setAccessibleName(f"{word} view")
            b.setObjectName("stageViewMode")
            b.clicked.connect(lambda _=False, k=key: self._view_mode(k))
            self._view_lay.insertWidget(self._view_lay.indexOf(self.view_more), b)
            self.view_buttons[key] = b
            self._words[b] = (word, icon_name)
        self.set_view_mode(current)
        self._fold(self.compact)
        self.place()

    def _view_more_menu(self) -> None:
        from PySide6.QtGui import QCursor
        from PySide6.QtWidgets import QMenu

        m = QMenu(self.view_more)
        for k, b in self.view_buttons.items():
            if b.isHidden():
                word, icon_name = self._words[b]
                m.addAction(icon(icon_name or "options"), word, lambda k=k: self._view_mode(k))
        m.popup(QCursor.pos())

    def _fit_view_leg(self, room: int) -> None:
        """Show as many view modes as fit in ``room`` px of leg; the rest go into the More button's menu."""
        for b in self.view_buttons.values():
            b.setVisible(True)
        self.view_more.setVisible(False)
        self._view_lay.invalidate()
        if self._view_lay.sizeHint().height() <= room:
            return
        self.view_more.setVisible(True)
        for b in reversed(list(self.view_buttons.values())):  # the last modes leave first, never the latched one
            if b.isChecked():
                continue
            b.setVisible(False)
            self._view_lay.invalidate()
            if self._view_lay.sizeHint().height() <= room:
                return

    def _view_mode(self, key: str) -> None:
        self.set_view_mode(key)
        if self.on_view_mode is not None:
            self.on_view_mode(key)

    def set_view_mode(self, key: str | None) -> None:
        for k, b in self.view_buttons.items():
            b.setChecked(k == key)
        if key in self.view_buttons and self.view_buttons[key].isHidden():  # picked from More: it joins the leg
            self.place()

    def set_heat_scale(self, word: str, unit: str, rng, shown: bool) -> None:
        """Heatmap's scale in the bottom arm: the quantity and its (min, max) for this frame (None: no data)."""
        self.heat_scale.set_scale(word, unit, rng)
        if self.heat_scale.isVisible() != shown:
            self.heat_scale.setVisible(shown)
            # the scale must not crush the ruler: keep it scrubbable, so narrow windows shed CAM and the cache first
            self.ruler.setMinimumWidth(140 if shown else 48)
        self._replace()

    def set_light(self, label: str, shown: bool) -> None:
        """The lighting button in the bottom arm: the preset in use, shown while the view draws the shot's light."""
        text = f"Light: {label}"
        if self._light_full != text:
            self._light_full = text
            self.light_btn.setText(text)
            self.light_btn.setAccessibleName(text)
            self.light_btn.updateGeometry()
        self._light_on = shown
        self._replace()

    def set_camera(self, text: str) -> None:
        """The view's camera, as the bottom arm shows it (e.g. "persp 33mm")."""
        self.cam_label.setText(f"<span style='color:{TOKENS['text.tertiary']}'>CAM</span> {text.upper()}")

    def set_drawers(self, open_: set[str]) -> None:
        """Open exactly these drawers (the rest close); only a change moves anything."""
        for n, b in self.drawer_buttons.items():
            b.setChecked(n in open_)
        self.frame_btn.setChecked("Timeline" in open_)
        self.map_btn.setChecked("Map" in open_)
        self.library_btn.setChecked("Library" in open_)
        self.open = [n for n in DRAWERS if n in open_ and n in self.drawers]
        for n, d in self.drawers.items():
            if n not in open_:
                d.close_(self.animate and self.host.isVisible())
        self.place(opening=True)

    def set_scene(self, name: str, saved: bool, cached: int | None = None, baked: int = 0) -> None:
        self.scene_label.setText(name)
        self.scene_label.setToolTip(name)
        c, glyph = state_mark("cooked" if saved else "stale")
        word = "saved" if saved else "not saved"
        self.saved_label.setText(f"<span style='color:{c}'>{glyph}</span> {word}")
        self.saved_label.setToolTip("Ctrl+S saves" if not saved else "Everything is saved")
        # one fixed-width slot, always there, so the arm never shifts while frames cook (judges r12)
        # a bake writes its frames to the cache file, not to the frames cooked here: name both, never one number
        # for two things ("cached to 1" next to "21 frames safe", judges r12)
        text = "no cache" if cached is None else f"cached to {cached}"
        if baked:
            text = f"baked {baked}" if cached is None else f"{text} · baked {baked}"
        self.cache_label.setText(text)
        self.cache_label.setToolTip(f"{baked} frames baked to the cache file (File > Export > Cache)" if baked else "")
        self.cache_label.setMinimumWidth(self.cache_label.fontMetrics().horizontalAdvance("cached to 0000") + 4)
        self._cached = cached
        self.ruler.set_range(self.ruler.frame, self.ruler.end, cached)
        self._replace()

    def set_tool(self, word: str | None, icon_name: str | None, shown: bool) -> None:
        """The leg's foot: the last-used tool's word (None: no tools for this verb), latched while they show."""
        b = self.tool_btn
        b.setVisible(word is not None)
        if word is not None and self._words.get(b) != (word, icon_name or "tool_settings"):
            self._words[b] = (word, icon_name or "tool_settings")
            self._label(b)
            b.setToolTip(f"{word}: the last tool used. Click to show or hide the tools beside the verb")
            self._replace()
        b.setChecked(bool(word) and shown)

    def set_selection(self, name: str | None, place: tuple[int, int] | None = None) -> None:
        """The chip names the selection; ``place`` (index from 1, count) adds where it is in the scene."""
        walk = bool(place) and place[1] > (1 if place[0] else 0)  # somewhere else to go
        for b in (self.prev_btn, self.next_btn):
            b.setEnabled(walk)
        text = name or "Nothing selected"
        if name and place and place[0]:
            text = f"{name} · {place[0]} of {place[1]}"
        if self.mode != "object":  # Edit mode owns the chip; the object's name comes back with Object mode
            self._object_chip = text
            return
        if self._chip_full != text:
            self._chip_full = text
            self.chip.setText(text)
            self.chip.setToolTip(f"{text}. Click to open it in the Lens" if name else
                                 "The selection. Click to open it in the Lens")
            self._replace()

    def _mode(self, key: str) -> None:
        before = self.mode
        if self.on_mode is not None:
            self.on_mode(key)
        if self.mode == before:  # refused (or the same): keep the old latch
            for k, b in self.mode_buttons.items():
                b.setChecked(k == before)

    mode = "object"

    def set_mode(self, mode: str, words: str | None = None) -> None:
        """Latch the mode's button and show the mode word in the view arm (none in Object mode)."""
        self.mode = mode
        for k, b in self.mode_buttons.items():
            b.setChecked(k == mode)
        word = next((w for k, w, _t in MODE_ROW if k == mode), (words or "").split(" · ", 1)[0]) if mode != "object" else ""
        if self.mode_label.text() != word:
            self.mode_label.setText(word)
            self.mode_label.setVisible(bool(word))
            self._replace()
        # the chip says what the mode has selected (1 edge of hull); back in Object mode, the object again
        if mode != "object":
            if self._object_chip is None:
                self._object_chip = self._chip_full
            what = (words or "").split(" · ", 1)[-1] if words and " · " in words else ""
            self._set_chip(what if what and not what.startswith(("face", "edge", "vertex", "part")) else
                           f"Nothing selected · {what or 'face'} select")
        elif self._object_chip is not None:
            self._set_chip(self._object_chip)
            self._object_chip = None

    _object_chip: str | None = None

    def _set_chip(self, text: str) -> None:
        if self._chip_full != text:  # layout shortens the chip from _chip_full when room runs out
            self._chip_full = text
            self.chip.setText(text)
            self._replace()

    def set_hint(self, text: str, ms: int = 4000) -> None:
        """Show a one-line message above the bottom arm for ms (empty text hides it)."""
        if not text:
            self._hint_timer.stop()
            self._hint_done()
            return
        self.hint_label.setText(text)
        self.hint.show()
        self._fit(self.hint)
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
            self._fit(self.hint)
        else:
            self.hint.hide()

    def show_soon(self, on: bool) -> None:
        """Unfold (or fold) the verbs that are still being built."""
        self.more_btn.setChecked(on)
        word = "fewer" if on else f"{sum(not b.ready for b in self.verb_buttons.values())} more"
        self._words[self.more_btn] = (word, "options")
        self.more_btn.setAccessibleName("Fewer verbs" if on else "More verbs")
        self._label(self.more_btn)
        self.soon_label.setVisible(not on and not self.compact and bool(self.soon_label.text()))
        if hasattr(self, "group_buttons"):
            self._show_groups()
        else:
            for b in self.verb_buttons.values():
                if not b.ready:
                    b.setVisible(on)
        self.place()

    def set_playing(self, on: bool) -> None:
        self._playing = on
        self._play_face(self._play_icon_only)
        self._replace()

    def _light_face(self, face: int) -> None:
        """The lighting button's face: 0 "Light: <preset>", 1 "Light", 2 its icon. The accessible name
        always says the whole of it."""
        text = (self._light_full, "Light", "")[face]
        if self.light_btn.text() != text:
            self.light_btn.setText(text)
            self.light_btn.setIcon(QIcon() if text else icon(VERB_ICONS["Light"], size=16))
            self.light_btn.updateGeometry()

    def _library_face(self, icon_only: bool) -> None:
        """Library shows its word, or (bottom arm short of room) only its icon; its accessible name stays."""
        if self._library_shown is icon_only:
            return
        self._library_shown = icon_only
        b = self.library_btn
        b.setText("" if icon_only else "Library")
        b.setIcon(icon("file_folder", size=16) if icon_only else QIcon())
        b.setMinimumWidth(0)
        b.setMinimumWidth(b.sizeHint().width() + 6)  # its words clear the latch square
        b.updateGeometry()

    def _play_face(self, icon_only: bool) -> None:
        """Play shows its word, or (bottom arm short of room) only its icon; its name stays for tooltips and focus."""
        word = "Pause" if self._playing else "Play"
        if getattr(self, "_play_shown", None) == (word, icon_only):  # unchanged: no repaint (called every frame)
            return
        self._play_shown = (word, icon_only)
        self._play_icon_only = icon_only
        self.play_btn.setAccessibleName(word)
        if icon_only:
            if self.play_btn.text():
                self.play_btn.setText("")
            self.play_btn.setIcon(icon("pause" if self._playing else "play", size=16))
        else:
            self.play_btn.setIcon(QIcon())
            if self.play_btn.text() != word:
                self.play_btn.setText(word)
        self.play_btn.updateGeometry()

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

    def _frame_face(self, short: bool) -> None:
        """The frame as "0012 / 0240", or (bottom arm short of room) the current frame alone; the end is in the
        tooltip. The slot keeps one width as the digits change."""
        self._frame_short = short
        frame, end = self._frames
        self.frame_btn.setText(f"{frame:04d}" if short else f"{frame:04d} / {end:04d}")
        self.frame_btn.setToolTip(f"Frame {frame} of {end}. Click to open the Timeline")
        fm = self.frame_btn.fontMetrics()  # digits change every frame: keep the slot wide enough for 4 + 4
        # + the latch square's lead: the button latches while the Timeline is open and must not clip the digits
        lead = _n("latch.mark.size") + _n("space.1") + 7
        self.frame_btn.setMinimumWidth(fm.horizontalAdvance("0000" if short else "0000 / 0000") + 2 * _n("space.3") + lead)
        self.frame_btn.updateGeometry()

    def set_status(self, state: str, word: str, frame: int, end: int) -> None:
        c, glyph = state_mark(state)
        self.cook_label.setText(f"<span style='color:{c}'>{glyph}</span> {word}")
        self.cook_label.setToolTip(word)
        self._frames = (frame, end)
        self._frame_face(self._frame_short)
        self.cook_label.setMinimumWidth(min(self.cook_label.sizeHint().width(),
                                            self.cook_label.fontMetrics().horizontalAdvance("■ Cooking to 0000") + 4))
        self.ruler.set_range(frame, end, self._cached)
        self._replace()

    # -- folding (1366 x 768 and narrower) --------------------------------------------------------------
    def word(self, b: StageButton) -> str:
        """A button's word, shown or not (a folded leg shows the icon; the word stays its name)."""
        return self._words[b][0] if b in self._words else (b.text() or b.accessibleName())

    def _label(self, b: StageButton) -> None:
        """Show a leg button as its sideways word, or, folded, as its icon (the word stays its name)."""
        word, icon_name = self._words[b]
        self._leg_font(b)
        if (self.compact or (self.groups_short and b in self.group_buttons.values())) and icon_name:
            b.setText("")
            b.setIcon(icon(icon_name, size=16))
            b.set_vertical(False)
        else:
            b.setIcon(QIcon())
            b.setText(word)
            b.set_vertical(True)
        b.setAccessibleName(b.accessibleName() or word)
        b.updateGeometry()

    @staticmethod
    def _leg_font(b: StageButton) -> None:
        """Leg words are set in capitals with a little tracking, as the bible draws them sideways."""
        f = ui_font("size.sm", bold=True)
        f.setCapitalization(f.Capitalization.AllUppercase)
        f.setLetterSpacing(f.SpacingType.AbsoluteSpacing, 1.0)
        b.setFont(f)

    def _words_fit(self, H: int) -> bool:
        """Whether the verb leg in words ends above the room the view L needs at least (its arm and one row).
        Short of room, the folded group buttons turn to icons first (groups_short); only if that is not enough
        does the whole leg fold."""
        arm_h, cut, row = _n("l.arm"), _n("chamfer.l"), _n("size.row")
        view_h = arm_h + PAD + row + cut + PAD

        def fits() -> bool:
            main_h = arm_h + PAD + self._leg_lay.sizeHint().height() + cut + PAD
            return MARGIN + main_h + MARGIN + view_h + MARGIN <= H

        for short in (False, True):  # measure the words; place() folds back before anything is painted
            if self.compact or self.groups_short != short:
                self.groups_short = short
                self._fold(False)
            if fits():
                return True
        return False

    def _fold(self, compact: bool) -> None:
        self.compact = compact
        if compact:
            self.groups_short = False
        for b in self._words:
            self._label(b)
        self.soon_label.setVisible(not compact and not self.more_btn.isChecked() and bool(self.soon_label.text()))

    def _tighten(self, tight: bool) -> None:
        """Very narrow windows: Undo, Redo and Search keep their names as icons (tooltips and focus say them)."""
        self.tight = tight
        # a row that cannot fit is squashed by Qt, whose rounding puts the last button a pixel past the end: keep 2 spare
        self._arm_lay.setContentsMargins(0, 0, 2 if tight else 0, 0)
        for b, (word, icon_name) in self._arm_icons.items():
            if tight:
                b.setText("")
                b.hint = ""
                b.setIcon(icon(icon_name, size=16))
            else:
                b.setIcon(QIcon())
                b.setText(word)
                b.hint = "Ctrl K" if b is self.search_btn else ""
            b.setAccessibleName(word)
            b.updateGeometry()
        for (_k, word, _tip), b in zip(MODE_ROW, self.mode_buttons.values(), strict=True):
            b.setText(word[0] if tight else word)  # one letter each; the name stays in the tooltip and for readers
            b.updateGeometry()
        self.search_btn.setMinimumWidth(0 if tight else self.SEARCH_W)  # an icon when tight, a field otherwise
        for b in self.drawer_buttons.values():  # tight: plain case, no tracking, so every word keeps 32 px
            b.setProperty("caps", False if tight else None)
            b.updateGeometry()
        self.scene_label.setMaximumWidth(140 if tight else 16777215)
        if not tight:
            for b in self.mode_buttons.values():
                b.setVisible(True)
            self.scene_label.setVisible(True)
            self.saved_label.setVisible(True)

    def _arm_need(self) -> int:
        """Width the arm's buttons really take: a fresh size hint, never less than the layout's minimum (with some
        system fonts the cached hint runs a few px short of what the buttons are then laid out at)."""
        self._arm_lay.invalidate()
        return max(self._arm_lay.sizeHint().width(), self._arm_lay.minimumSize().width())

    def _squeeze(self, avail: int) -> None:
        """Still too wide when tight (wide system fonts, 200% zoom): the scene name gives up width first, then the
        saved word goes, then the name itself (the window title keeps it), so every button on the arm stays
        whole. Last, modes fold away from the end of their row, never the one in use (Ctrl+Tab still has them all)."""
        for b in self.mode_buttons.values():
            b.setVisible(True)
        self.scene_label.setMaximumWidth(140)
        self.scene_label.setVisible(True)
        self.saved_label.setVisible(True)
        over = self._arm_need() - avail
        if over > 0:
            self.scene_label.setMaximumWidth(max(48, 140 - over))
            over = self._arm_need() - avail
        if over > 0:
            self.saved_label.setVisible(False)
            over = self._arm_need() - avail
        if over > 0:
            self.scene_label.setVisible(False)
            over = self._arm_need() - avail
        for k in reversed(list(self.mode_buttons)):
            if over <= 0:
                break
            if k not in ("object", self.mode):
                self.mode_buttons[k].setVisible(False)
                over = self._arm_need() - avail

    # -- placement -----------------------------------------------------------------------------------
    def _fit(self, w: QWidget) -> None:
        w.adjustSize()
        self.place()

    def leg_width(self) -> int:
        return _n("l.leg.icons" if self.compact else "l.leg")

    def top_y(self) -> int:
        """The first free row under the toolbar arm (drawers and the tool shelf start here)."""
        return MARGIN + _n("l.arm") + MARGIN

    tooth = 0  # px of the verb's tools flying out beside the leg (MainWindow sets it; 0 when they are hidden)
    feet: dict[str, int] = {}  # side panel -> px at its foot for its verb's tools (Pattern's cloth tools)

    def leg_x(self) -> int:
        """The first column right of the verb leg, where the verb's tools fly out."""
        return MARGIN + self.leg_width() + MARGIN

    def left_x(self) -> int:
        """The first free column right of the verb leg and its tools."""
        return self.leg_x() + self.tooth

    def right_x(self) -> int:
        """The last free column left of the view-mode leg."""
        return self.shot_rect().right() + 1 - MARGIN - self.leg_width() - MARGIN

    def floor_y(self) -> int:
        """The last free row above the bottom arm."""
        return self.shot_rect().bottom() + 1 - MARGIN - _n("l.arm") - MARGIN

    # -- benches: the pinned frame and what the shot keeps -------------------------------------------------------
    def rail_right(self) -> int:
        return MARGIN + self.leg_width()

    def pin_lay(self) -> PinLayout | None:
        """The pinned frame's layout, or None when nothing is pinned or the window is too narrow to pin."""
        b = self.bench
        W, H = self.host.width(), self.host.height()
        if b.edge is None or not b.groups or not can_pin(W) or self.full:  # Full view: the graph takes the window
            return None
        return pin_layout(W, H, b.edge, b.share, self.rail_right(), tuple(b.splits))

    def shot_rect(self) -> QRect:
        """What the shot keeps: the whole window, or the window less a pinned frame (the Ls and floating cards
        live in here, and the camera frames the subject in it)."""
        lay = self.pin_lay()
        return QRect(lay.shot) if lay is not None else QRect(0, 0, self.host.width(), self.host.height())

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
            names = [n for n in getattr(self, "open", []) if n in self.drawers and n != "Map"]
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
            if n in DRAWERS and DRAWERS[n][0] not in sides:
                sides.add(DRAWERS[n][0])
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
        dx, dy = view_shift(QRect(0, 0, self.host.width(), self.host.height()), self.shot_rect())
        return dx, dy - self.lift_px()

    def slots(self) -> dict[str, QRect]:
        """Where each open drawer sits: fixed slots from the viewport size and which drawers are open.

        A bottom drawer grows upward from the bottom arm (bible "Timeline drawer"): it starts where the arm starts,
        ends at the view-mode leg, is at most a quarter of the window high and never reaches into the centre third.
        Side panels float at the sides, beside the toolbar arm and the legs, and stop above a bottom drawer only
        where the two would meet."""
        H = self.shot_rect().height()
        row = _n("size.row")
        top, left, right, floor = self.top_y(), self.left_x(), self.right_x(), self.floor_y()
        out: dict[str, QRect] = {}
        lay = self.pin_lay()
        held = self.pinned_names()
        if lay is not None:  # the frame's groups: each shows its active tab's drawer, inset from the glass rim
            inset = _n("space.1")
            for g, a, r in zip(self.bench.groups, self.bench.active, lay.groups):
                n = self.drawer_of(a if a in g else g[0])
                if n in self.drawers:
                    out[n] = r.adjusted(inset, 0, -inset, -inset)
        open_ = [n for n in getattr(self, "open", []) if n not in held]
        bottom: QRect | None = None
        full = set(self.full) & set(open_)  # a bottom drawer in full view (the Graph, N3)
        for n in open_:
            if DRAWERS[n][0] == "bottom" and n not in full:
                out[n] = bottom = QRect(*self._bottom_slot(n, H, top, left, right, floor, row))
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
        for n in full:  # the whole view between the two Ls, up to an open right drawer
            edge = min([r.left() - MARGIN for k, r in out.items() if DRAWERS[k][0] == "right"] or [right])
            out[n] = QRect(left, top, max(row * 8, edge - left), max(row * 4, floor - top))
        return out

    def _bottom_slot(self, n, H, top, left, right, floor, row) -> tuple[int, int, int, int]:
        # the Timeline is a strip that the Dope Sheet (a posed character's keys) grows by its rows; the Graph needs
        # room. Both stop at a quarter of the window and at the centre third's lower edge (re-judge, Ingrid)
        extra = int(getattr(self, "timeline_extra", 0))
        h = 168 + extra if n == "Timeline" else max(200, int(H * 0.3))
        mid = centre_third(self.shot_rect().width(), H)
        h = min(h, int(H * DRAWER_MAX), floor - (mid.bottom() + 1))
        h = max(h, min(row * 3, floor - top - row * 2))  # a tiny window still shows a ruler and a track
        x = self.view_l.x() if hasattr(self, "view_l") else left
        x = max(left, min(x, right - row * 8))
        return x, floor - h, right - x, h

    def lift_px(self) -> int:
        """How far the shot moves up for the open bottom drawer: the free view above it keeps the subject centred."""
        held = self.pinned_names()
        r = next((r for n, r in self.slots().items() if DRAWERS[n][0] == "bottom" and n not in held), None)
        return 0 if r is None else max(0, (self.shot_rect().height() - r.top()) // 2)

    def free_floor(self) -> int:
        """The last free row above the bottom arm, or above the open bottom drawer."""
        held = self.pinned_names()
        tops = [r.top() for n, r in self.slots().items() if DRAWERS[n][0] == "bottom" and n not in held]
        return min(tops) - MARGIN if tops else self.floor_y()

    def _sync_lift(self, animate: bool) -> None:
        """Move the shot only when a bottom drawer opens, closes or swaps; never on a resize or a growing strip."""
        held = self.pinned_names()
        now = next((n for n in getattr(self, "open", []) if DRAWERS[n][0] == "bottom" and n not in held), None)
        lay = self.pin_lay()
        # a pinned frame re-frames whenever what the shot keeps changes (pin, unpin, drag, a window resize)
        key = (now, None if lay is None else lay.shot.getRect())
        if key == self._shift_key:
            return
        self._shift_key = key
        self._lift_for = now
        if self.on_view_lift is not None:
            dx, dy = self.view_shift_px()
            self.on_view_lift((dx, dy) if dx or dy else 0, animate)

    def _usual_width(self, n: str) -> int:
        """A side panel's width when the user has not dragged it: it stops short of the centre third (bible "Panels
        float"), down to 200 px on a very small window."""
        W, H = self.shot_size()
        mid = centre_third(W, H)
        if DRAWERS[n][0] == "right":
            w, room = max(280, min(360, int(W * 0.27))), self.right_x() - (mid.right() + 1) - MARGIN
        else:
            w = max(400, min(640, int(W * 0.34))) if n in ("Pattern", "Map", "Library") else max(240, min(320, int(W * 0.24)))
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

    def resize_drawer(self, n: str, width: int | None) -> None:
        """The grip moved (None: back to the usual width)."""
        if width is None:
            self.widths.pop(n, None)
        else:
            self.widths[n] = int(width)
            self.widths[n] = self.drawer_width(n)  # store what fits, so a later drag starts from what is seen
        self.place()

    def _place_main(self, W: int) -> int:
        """Shape the main L; returns the bottom of its leg (in host coordinates)."""
        arm_h, leg_w, cut = _n("l.arm"), self.leg_width(), _n("chamfer.l")
        room = W - 2 * MARGIN
        slack = 16  # size hints run a few px short with some system fonts (Windows CI: Graph 2 px past the arm)
        if self.tight and leg_w + PAD + self._wide_need + cut + slack <= room:
            self._tighten(False)  # room came back for the full words (judged on their width, not the icons')
        if not self.tight:
            self._wide_need = self._arm_need()  # what the full words take; tight ends only once that fits again
            if leg_w + PAD + self._wide_need + cut + slack > room:
                self._tighten(True)
        if self.tight:
            self._squeeze(room - leg_w - PAD - cut)
        arm_w = min(self._arm_need(), room - leg_w - PAD - cut)
        lw = leg_w + PAD + arm_w + cut
        leg = self._leg_lay.sizeHint()
        lh = arm_h + PAD + leg.height() + cut + PAD
        self.main_l.shape_to(lw, lh, arm_h, leg_w)
        self.main_l.move(MARGIN, MARGIN)
        self.main_l.arm.setGeometry(leg_w + PAD, PAD, arm_w, arm_h - 2 * PAD)
        self.main_l.leg.setGeometry(PAD, arm_h + PAD, leg_w - 2 * PAD, leg.height())
        return MARGIN + lh

    def _place_view(self, W: int, H: int, main_bottom: int) -> None:
        arm_h, leg_w, cut = _n("l.arm"), self.leg_width(), _n("chamfer.l")
        top = H - MARGIN - arm_h
        lay = self._bottom_lay
        # the arm starts a fifth in, so the two Ls never close into a frame; it may reach further left only past
        # the verb leg's end (or, narrow, right next to it) when its readouts need the room
        start = int(W * 0.2)
        least = MARGIN + leg_w + MARGIN if main_bottom > top - MARGIN else MARGIN
        for w in (self.cam_label, self.cache_label, self.cook_label):
            w.setVisible(True)
        if self.chip.text() != self._chip_full:
            self.chip.setText(self._chip_full)
            self.chip.updateGeometry()
        self._light_face(0)
        if self.light_btn.isHidden() == self._light_on:
            self.light_btn.setVisible(self._light_on)
        if self._play_icon_only:
            self._play_face(False)
        if self._frame_short:
            self._frame_face(False)
        # the light's name goes before the arm reaches further left: "Light", then its icon; the word comes back
        # where the arm has to reach further anyway
        # (and so does the Library's word, last)
        for face, library in ((0, False), (1, False), (2, False), (2, True)) if self._light_on else ((0, False), (0, True)):
            self._light_face(face)
            self._library_face(library)
            lay.invalidate()
            if W - MARGIN - start >= cut + 2 * PAD + lay.minimumSize().width() + leg_w:
                break
        else:
            self._light_face(1 if self._light_on else 0)
            self._library_face(False)
        for drop in (None, self.cam_label, self.cache_label):  # shed the least needed readouts first
            if drop is not None:
                drop.setVisible(False)
            lay.invalidate()  # a hidden readout leaves the minimum only once the layout is asked again
            need = cut + 2 * PAD + lay.minimumSize().width() + leg_w  # the view L's width: arm + its cut, pads, leg
            if W - MARGIN - start >= need:
                break
            start = max(least, W - MARGIN - need)
            if W - MARGIN - start >= need:
                break
        def short() -> int:
            lay.invalidate()
            return cut + 2 * PAD + lay.minimumSize().width() + leg_w - (W - MARGIN - start)

        # still short (wide system fonts at 200% zoom): the light keeps only its icon, the selection name shortens,
        # then Play keeps only its icon, then the frame shows only the current frame, and last the light goes (the Z menu and the Light tool
        # keep its presets), then the cook state in words; no button is ever cut
        fm = self.chip.fontMetrics()
        floor = fm.horizontalAdvance("Wwww…")
        for step in ("light", "library", "name", "name", "play", "frame", "name", "name", "no light", "no cook"):
            over = short()
            if over <= 0:
                break
            if step == "light":
                self._light_face(2)
                continue
            if step == "library":
                self._library_face(True)
                continue
            if step == "no light":
                self.light_btn.setVisible(False)
                continue
            if step == "no cook":
                self.cook_label.setVisible(False)
                continue
            if step == "play":
                self._play_face(True)
                continue
            if step == "frame":
                self._frame_face(True)
                continue
            keep = max(floor, fm.horizontalAdvance(self.chip.text()) - over)
            text = fm.elidedText(self._chip_full, Qt.TextElideMode.ElideRight, keep)
            if text != self.chip.text():
                self.chip.setText(text)
                self.chip.updateGeometry()
        vw = W - MARGIN - start
        # the leg may rise only as far as the main L allows: above its foot only where it is clear of it sideways
        main = self.main_l.geometry()
        # under the toolbar arm it may rise to the arm (a pinned frame narrows the shot, so the arm often reaches
        # over the view leg's column); only beside the verb leg must it stay below the main L's foot
        if W - MARGIN - leg_w > MARGIN + self.leg_width() + MARGIN and W - MARGIN - leg_w <= main.right() + MARGIN:
            ceiling = main.top() + _n("l.arm") + MARGIN
        else:
            ceiling = main_bottom + MARGIN if W - MARGIN - leg_w <= main.right() + MARGIN else MARGIN
        self._fit_view_leg(H - MARGIN - arm_h - PAD - cut - PAD - ceiling)
        leg = self._view_lay.sizeHint()
        vh = arm_h + PAD + leg.height() + cut + PAD
        self.view_l.shape_to(vw, vh, arm_h, leg_w)
        self.view_l.move(start, H - MARGIN - vh)
        self.view_l.arm.setGeometry(cut + PAD, vh - arm_h + PAD, vw - leg_w - cut - 2 * PAD, arm_h - 2 * PAD)
        self.view_l.leg.setGeometry(vw - leg_w + PAD, cut + PAD, leg_w - 2 * PAD, leg.height())

    def _layout_key(self) -> tuple:
        lays = (self._arm_lay, self._leg_lay, self._bottom_lay, self._view_lay)
        return (self.host.width(), self.host.height(), tuple(lay.sizeHint().toTuple() for lay in lays),
                self._bottom_lay.minimumSize().width(), self.hint.isVisible(), self.hint.sizeHint().width(),
                self._light_on, self._light_full, tuple(getattr(self, "open", [])), int(getattr(self, "timeline_extra", 0)),
                tuple(self.drawers[n].fit_height() for n in getattr(self, "open", [])), self.bench.to_json())

    def _replace(self) -> None:
        """Re-place only when something that sizes a part changed (status text changes every frame)."""
        if getattr(self, "_placed_key", None) != self._layout_key():
            self.place()

    def place(self, opening: bool = False) -> None:
        if not hasattr(self, "drawers"):  # still being built
            return
        W = self.host.width()
        lay = self.pin_lay()
        if self.on_pin_state is not None and self.bench.edge is not None:
            self.on_pin_state(lay is not None)
        SW, SH = self.shot_size()
        # icons below COMPACT_W, and also when the words would run the verb leg into the view L (short windows,
        # or wide system fonts that make every sideways word longer)
        compact = W < COMPACT_W or not self._words_fit(SH)
        if compact != self.compact or not getattr(self, "_folded_once", False):
            self._folded_once = True
            self._fold(compact)
        main_bottom = self._place_main(SW)
        self._place_view(SW, SH, main_bottom)
        for n, d in self.drawers.items():
            d.set_pinned(n in self.pinned_names())
        if lay is not None:
            self.pin_frame.set_groups(self.bench.groups, self.bench.active)
            self.pin_frame.place_in(lay, str(self.bench.edge))
        else:
            self.pin_frame.hide()
        self.hint.resize(min(self.hint.sizeHint().width(), max(120, self.right_x() - self.left_x())),
                         _n("size.row") + _n("space.2"))
        slots = self.slots()
        low = next((r for n, r in slots.items() if DRAWERS[n][0] == "bottom"), None)
        if low is None:
            hy = self.view_l.y() + self.view_l.height() - _n("l.arm") - MARGIN - self.hint.height()
            hx = (SW - self.hint.width()) // 2
        else:  # in the open drawer's title row, between its title and its buttons, so it stays below the centre
            # and never covers the title or the close button: at most the middle half of the row
            self.hint.resize(min(self.hint.width(), low.width() // 2), self.hint.height())
            hy = low.top() + _n("space.2") // 2
            hx = low.left() + (low.width() - self.hint.width()) // 2
        self.hint.move(max(self.left_x(), hx), hy)
        for n, r in slots.items():
            pinned = n in self.pinned_names()  # a pinned panel never slides: the frame is already there
            self.drawers[n].open_at(r, animate=opening and self.animate and self.host.isVisible() and not pinned)
        for n in self.pinned_names() - set(slots):  # behind another tab
            if n in self.drawers:
                self.drawers[n].close_(False)
        self.pin_frame.raise_()
        for w in (*self.drawers.values(), *self.parts, self.hint):
            w.raise_()
        self._chain_focus()
        self._sync_lift(opening and self.animate and self.host.isVisible())
        self._placed_key = self._layout_key()
        if self.on_place is not None:
            self.on_place()

    def focus_order(self) -> list[QWidget]:
        """Tab order (re-judge, Ingrid): the toolbar arm left to right, the verb leg top to bottom, the bottom arm
        left to right, then the view modes top to bottom. Only what is shown takes part."""
        arm = [self.menu_btn, self.add_btn, self.undo_btn, self.redo_btn, self.search_btn,
               *self.drawer_buttons.values()]
        leg = []
        for v in VERBS:  # the rail top to bottom: a folded group's button, then the open group's verbs
            if v.name == next(u.name for u in VERBS if u.group == v.group):
                leg.append(self.group_buttons[v.group])
            leg.append(self.verb_buttons[v.name])
        leg += [self.more_btn, self.tool_btn]
        bottom = [self.map_btn, self.library_btn, self.prev_btn, self.chip, self.next_btn, self.heat_scale, self.light_btn,
                  self.ruler, self.frame_btn, self.jobs_btn, self.cancel_btn,
                  self.play_btn]
        modes = [*self.view_buttons.values(), self.view_more]
        return [w for w in (*arm, *leg, *bottom, *modes) if not w.isHidden()]

    def _chain_focus(self) -> None:
        order = self.focus_order()
        for a, b in zip(order, order[1:]):
            QWidget.setTabOrder(a, b)

    def show(self, on: bool = True) -> None:
        for w in self.parts:
            w.setVisible(on)
        if not on:
            self.hint.hide()
            self._note = ""
            for d in self.drawers.values():
                d.close_(False)
            self.pin_frame.hide()
            self.open = []
            for b in (*self.drawer_buttons.values(), self.frame_btn, self.map_btn, self.library_btn):
                b.setChecked(False)
            self._sync_lift(False)  # leaving the Stage gives the shot back where it was
        if on:
            self.place()

    def eventFilter(self, obj, event) -> bool:
        if obj is self.host and event.type() == QEvent.Resize:
            self.place()
        return False
