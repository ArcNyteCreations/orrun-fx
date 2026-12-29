# SPDX-License-Identifier: GPL-3.0-or-later
"""The right sidebar: the thick leg of the bottom-right L (owner's layout, 2026-12-23).

Blender's right column inside the Stage's own panel: the object list on top, a grip, and the properties below it with
a column of icon tabs (the active tool, render, scene, object, light...). It is always there, so what you click is
always described in one place; nothing pops up over the shot. N hides it and brings it back.

A SidePage stands where a floating right-hand drawer stood: same name, same body, same calls, but its place is a tab
here. The sidebar paints no background: the L behind it is the panel.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QEvent, QSize, Qt, QTimer
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QSplitterHandle,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..icons import icon
from ..theme import TOKENS
from .components import StageButton, ui_font
from .paint import colour

# page -> (icon, tip): the tab column, top to bottom. "Tool" is the mode's brushes and settings; it shows only while
# a mode with settings is on (Edit, Sculpt, Paint, Rig, Curve, Retopo).
TABS = {
    "Tool": ("tool_settings", "Tool: the active mode's tool and its settings"),
    "Render": ("render_still", "Render: samples, light paths, motion blur and color"),
    "Output": ("output", "Output: size, frame range, file and format"),
    "Cameras": ("view_camera", "Cameras: the shot's cameras, lenses, rigs and takes"),
    "Scene": ("scene_data", "Scene: units, gravity, frame rate, solvers"),
    "World": ("world", "World: the sky, HDRI or color round the scene, the night, fog and the backdrop"),
    "Lighting": ("light_sun", "Lighting: presets, lights and exposure"),
    "Lens": ("object_data", "Object: everything about the selected object"),
    "Person": ("person", "Person: make someone, dress them, and tell them what to do"),
    "Pose": ("pose_hlt", "Pose: turn the character's joints, hands and feet, by map, slider or number"),
    "Muscles": ("outliner_ob_armature", "Muscles: the character's muscles, bones, fat and skin"),
    "Terrain": ("terrain", "Terrain: pick a landform, shape and paint it, and set how finely it is built"),
    "Agent": ("info", "Agent Activity: what agents did on this scene"),
}
# what each tab is about, in colour (mockup v4; Blender tints its tabs the same way)
TINTS = {"Lighting": "tint.lamp", "World": "tint.scene", "Scene": "tint.scene", "Lens": "tint.shape", "Person": "tint.data", "Muscles": "tint.data", "Pose": "tint.data", "Terrain": "tint.data",
         "TRANSFORM": "tint.shape", "VISIBILITY": "tint.sim", "DISPLAY": "tint.sim", "PHYSICS": "tint.sim", "MODIFIERS": "tint.shape", "CONSTRAINTS": "tint.shape", "MATERIAL": "tint.scene", "NODES": "tint.data"}
TITLES = {"Lens": "Object", "Agent": "Agent Activity"}  # a page's title where its name is not the word
ONLY_WITH = ("Person", "Pose", "Muscles", "Terrain")  # pages about one kind of thing: a tab only when the scene has one
SPLIT = 0.30  # the object list's usual share of the sidebar's height
LIST_MIN, PROPS_MIN = 96, 160  # px each part keeps when the grip is dragged


def _n(key: str) -> int:
    return int(TOKENS[key])


def side_width(window: int) -> int:
    """The sidebar's usual width: a fifth of the window, never too narrow for a label beside a number field."""
    return min(420, max(300, int(window * 0.2)))


class SidePage(QWidget):
    """One tab's page: a title row, then its panel."""

    side = "side"
    pinned = False
    resizable = False
    focused = False
    fit: Callable[[], int] | None = None

    def __init__(self, name: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.name = name
        self.setObjectName("sidePage")
        self.body: QWidget | None = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(_n("space.1"))
        self.head = QHBoxLayout()
        self.head.setContentsMargins(_n("space.2"), 0, 0, 0)
        self.title = QLabel(TITLES.get(name, name))
        self.title.setObjectName("drawerTitle")
        self.title.setFont(ui_font("size.md", bold=True))
        self.title.setMinimumWidth(0)
        self.title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.head.addWidget(self.title, 1)
        lay.addLayout(self.head)
        self.body_lay = QVBoxLayout()
        self.body_lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(self.body_lay, 1)
        self.caption = self.title  # the old drawer's caption line: the title says it now

    def add_header_button(self, b: QWidget) -> None:
        self.head.addWidget(b)

    def set_body(self, w: QWidget | None) -> QWidget | None:
        """Put a panel in the page (None takes it out); returns the panel it held before."""
        old = self.body
        if old is not None:
            self.body_lay.removeWidget(old)
            old.setParent(None)
        self.body = w
        if w is not None:
            w.setMinimumWidth(0)
            w.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
            self.body_lay.addWidget(w)
            w.show()
        return old

    def set_caption(self, text: str) -> None:
        if text and self.title.text() != text:
            self.title.setText(text)
            self.title.setToolTip(text)

    def set_focused(self, on: bool) -> None:
        """The L is one panel: focus shows on the control itself, not on a frame round the page."""
        self.focused = on

    def fit_height(self) -> int | None:
        return None

    @property
    def is_open(self) -> bool:
        return self.isVisible()


class _Grip(QSplitterHandle):
    """The bar between the object list and the properties: a rule with a small handle in the middle."""

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        y = self.height() // 2
        p.fillRect(0, y, self.width(), 1, colour(str(TOKENS["panel.edge"])))
        p.fillRect(self.width() // 2 - 14, y - 2, 28, 4,
                   colour(str(TOKENS["text.dim" if self.underMouse() else "text.faint"])))
        p.end()

    def enterEvent(self, e) -> None:
        self.update()
        super().enterEvent(e)

    def leaveEvent(self, e) -> None:
        self.update()
        super().leaveEvent(e)

    def mouseDoubleClickEvent(self, _e) -> None:
        split: Any = self.splitter()
        split.usual()


class _Split(QSplitter):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(Qt.Orientation.Vertical, parent)
        self.setHandleWidth(12)
        self.setChildrenCollapsible(False)
        self.touched = False
        self.splitterMoved.connect(lambda *_: setattr(self, "touched", True))

    def createHandle(self) -> QSplitterHandle:
        h = _Grip(self.orientation(), self)
        h.setToolTip("Drag to give the object list or the properties more room; double-click for the usual split")
        return h

    def usual(self) -> None:
        self.touched = False
        self._share()

    def _share(self) -> None:
        h = self.height()
        top = max(LIST_MIN, int(h * SPLIT))
        self.setSizes([top, max(1, h - top)])

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        if not self.touched:
            self._share()


class Sidebar(QWidget):
    """Objects over Properties. ``on_page(name)``: a tab was clicked."""

    def __init__(self, pages: list[str], parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("stageSidebar")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.on_page: Callable[[str], None] | None = None
        self.on_top: Callable[[], None] | None = None  # another page or tab was picked: it starts at its top
        self._laying = False
        self.page = "Lens"
        self.tray_tabs: dict[str, StageButton] = {}
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.split = _Split(self)
        lay.addWidget(self.split)
        # -- the object list ---------------------------------------------------------------------------------
        self.objects = QWidget()
        self.objects.setObjectName("sideObjects")
        self.objects.setMinimumHeight(LIST_MIN)
        ol = QVBoxLayout(self.objects)
        ol.setContentsMargins(0, 0, 0, 0)
        ol.setSpacing(_n("space.1"))
        self._find_row = QHBoxLayout()
        self._find_row.setContentsMargins(0, 0, 0, 0)
        self._find_row.setSpacing(_n("space.1"))
        ol.addLayout(self._find_row)
        self._objects_lay = ol
        self.split.addWidget(self.objects)
        # -- the properties: a column of icon tabs beside the page ---------------------------------------------
        self.props = QWidget()
        self.props.setObjectName("sideProps")
        self.props.setMinimumHeight(PROPS_MIN)
        pl = QHBoxLayout(self.props)
        pl.setContentsMargins(0, _n("space.1"), 0, 0)
        pl.setSpacing(_n("space.1"))
        self.tab_scroll = QScrollArea()
        self.tab_scroll.setObjectName("sideTabs")
        self.tab_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.tab_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.tab_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.tab_scroll.setWidgetResizable(True)
        self.tab_scroll.setFixedWidth(34)
        self.tab_scroll.setStyleSheet("QScrollArea#sideTabs, QWidget#sideTabCol { background: transparent; }")
        col = QWidget()
        col.setObjectName("sideTabCol")
        tl = QVBoxLayout(col)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.setSpacing(2)
        self.tabs: dict[str, StageButton] = {}
        group = QButtonGroup(self)
        group.setExclusive(True)
        for name, (icon_name, tip) in TABS.items():
            b = StageButton("", tip, checkable=True, kind="slab")
            b.setObjectName(f"sideTab_{name}")
            b.setAccessibleName(tip.split(":")[0])
            tint = TINTS.get(name, "text")
            b.setIcon(icon(icon_name, tint, tint, size=18))
            b.setProperty("tag", "left")
            b.setIconSize(QSize(18, 18))
            b.setProperty("quiet", True)
            b.clicked.connect(lambda _=False, n=name: self._pick(n))
            group.addButton(b)
            b.setVisible(name in pages or name == "Scene")
            tl.addWidget(b)
            self.tabs[name] = b
            if name == "Lens":  # under Object: the selected object's other groups of settings (lens_trays.py)
                self.tray_lay = QVBoxLayout()
                self.tray_lay.setSpacing(2)
                tl.addLayout(self.tray_lay)
                self.group = group
        tl.addStretch(1)
        self.tab_scroll.setWidget(col)
        pl.addWidget(self.tab_scroll)
        rule = QWidget()
        rule.setFixedWidth(1)
        rule.setStyleSheet(f"background: {TOKENS['panel.edge']};")
        pl.addWidget(rule)
        self.stack = QStackedWidget()
        self.stack.setObjectName("sideStack")
        self.stack.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        pl.addWidget(self.stack, 1)
        self.split.addWidget(self.props)
        self.split.setStretchFactor(0, 0)
        self.split.setStretchFactor(1, 1)
        self.pages: dict[str, SidePage] = {}
        for name in ["Tool", *pages]:
            p = SidePage(name)
            self.pages[name] = p
            self.stack.addWidget(p)
        # the Tool page holds whichever mode's box is on; the box keeps its own code and only changes address
        self.tool_scroll = QScrollArea()
        self.tool_scroll.setObjectName("sideTool")
        self.tool_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.tool_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.tool_scroll.setStyleSheet("QScrollArea#sideTool, QWidget#sideToolBed { background: transparent; }")
        self.tool_bed = QWidget()
        self.tool_bed.setObjectName("sideToolBed")
        self.tool_scroll.setWidget(self.tool_bed)
        self.pages["Tool"].set_body(self.tool_scroll)
        self.pages["Tool"].title.hide()  # the mode's box says what it is
        self.tabs["Tool"].setVisible(False)
        self.trays: Any = None
        self.tray_state: dict = {}  # which tab the picked object opens on (its trays' own, kept while another page is open)
        self.there = dict.fromkeys(ONLY_WITH, False)
        self.show_page("Lens")

    def set_trays(self, trays, keep: bool = False) -> None:
        """The selected object's groups of settings as tabs of the one column (None: nothing with groups is picked; ``keep``: the
        same object is still picked and another page is open, so its tabs stay where they are, as in Blender)."""
        self.trays = trays
        if trays is None and keep:
            self.sync_trays()
            return
        if trays is not None:
            self.tray_state = trays.state
        keys = [k for k in trays.tabs if k != "DATA"] if trays is not None else []
        for k in keys:
            if k not in self.tray_tabs:
                src = trays.tabs[k]
                from ..object_tabs import WORDS

                b = StageButton("", f"{src.toolTip()} settings of the selected object", checkable=True, kind="slab")
                b.setObjectName(f"sideTray_{k}")
                b.setAccessibleName(src.toolTip())
                tint = TINTS.get(k, "text")
                b.setIcon(icon(WORDS[k][0], tint, tint, size=18))
                b.setProperty("tag", "left")
                b.setIconSize(QSize(18, 18))
                b.setProperty("quiet", True)
                b.clicked.connect(lambda _=False, key=k: self._pick_tray(key))
                self.group.addButton(b)
                self.tray_lay.addWidget(b)
                self.tray_tabs[k] = b
        for k, b in self.tray_tabs.items():
            b.setVisible(k in keys)
        if trays is not None:
            trays.dock(self.sync_trays)
        self.sync_trays()

    def _pick_tray(self, key: str) -> None:
        if self.page != "Lens":
            self._pick("Lens", key)
        if self.trays is not None:
            self.trays.show_tray(key)
        if self.on_top is not None:
            self.on_top()

    def sync_trays(self) -> None:
        """Light the tab of what shows, and dim the ones the settings filter found nothing in."""
        if self.trays is not None:
            for k, b in self.tray_tabs.items():
                b.setEnabled(k in self.trays.tabs and self.trays.tabs[k].isEnabled())
        if self.page == "Lens":
            now = (getattr(self.trays, "shown", None) or self.trays.state.get("tray", "DATA")) if self.trays is not None else "DATA"
            (self.tray_tabs.get(now) or self.tabs["Lens"]).setChecked(True)

    def _pick(self, name: str, tray: str = "DATA") -> None:
        if name == "Lens":  # its icon is the Object tab, whichever tab was open last
            self.tray_state["tray"] = tray
            if self.trays is not None:
                self.trays.show_tray(tray)
        self.show_page(name)
        if self.on_page is not None:
            self.on_page(name)
        if self.on_top is not None:
            self.on_top()

    def set_objects(self, find: QWidget, tree: QWidget, *buttons: QWidget) -> None:
        self._find_row.addWidget(find, 1)
        for b in buttons:
            self._find_row.addWidget(b)
        self._objects_lay.addWidget(tree, 1)
        find.show()
        tree.show()

    def set_there(self, **there: bool) -> None:
        """What the scene holds: the character and terrain pages have a tab once there is one, or while they are open."""
        self.there.update({k: v for k, v in there.items() if k in self.there})
        self._show_tabs()

    def _show_tabs(self) -> None:
        for k, on in self.there.items():
            self.tabs[k].setVisible(k in self.pages and (on or self.page == k))

    def show_page(self, name: str) -> None:
        """Light a tab and show its page. "Scene" is the Lens page's other half (one panel builds both)."""
        if name not in self.tabs:
            return
        self.page = name
        self._show_tabs()
        self.tabs[name].setChecked(True)
        self.sync_trays()
        self.pages["Lens"].title.setVisible(name == "Scene" or self.trays is None)  # an object's page starts with its name
        self.pages["Lens"].set_caption("Scene" if name == "Scene" else TITLES["Lens"])
        self.stack.setCurrentWidget(self.pages["Lens" if name == "Scene" else name])

    # -- the mode's box ------------------------------------------------------------------------------------
    def tool_width(self) -> int:
        return max(200, self.tool_scroll.viewport().width())

    def adopt(self, box: QWidget) -> None:
        """A mode's box lives on the Tool page from now on (hidden until its mode is on)."""
        box.setParent(self.tool_bed)
        box.setProperty("docked", True)
        for b in box.findChildren(StageButton):  # many short words in a narrow column: their own case, set close
            b.setProperty("dense", True)
            b.setProperty("tab", True)
            b.setFont(ui_font("size.xs"))
            b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)  # share the row evenly
        box.hide()
        box.installEventFilter(self)

    def eventFilter(self, obj, e) -> bool:
        if e.type() in (QEvent.Type.Show, QEvent.Type.Hide, QEvent.Type.LayoutRequest) and obj.parent() is self.tool_bed:
            self.lay_soon()
        return False

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self.lay_soon()

    def lay_soon(self) -> None:
        if not self._laying:
            self._laying = True
            QTimer.singleShot(0, self, self.lay_tools)

    def lay_tools(self) -> None:
        """Stack the visible boxes at the page's width, and show or hide the Tool tab with them."""
        self._laying = False
        w, y = self.tool_width(), 0
        boxes = [c for c in self.tool_bed.children() if isinstance(c, QWidget) and not c.isHidden()]
        for b in boxes:
            if b.width() != w:
                b.setFixedWidth(w)
            lay = b.layout()
            h = lay.totalHeightForWidth(w) if lay is not None else b.height()
            if h > 0 and h != b.height():
                b.setFixedHeight(h)
            b.move(0, y)
            y += b.height() + _n("space.2")
        self.tool_bed.resize(w, max(1, y))
        had = not self.tabs["Tool"].isHidden()
        self.tabs["Tool"].setVisible(bool(boxes))
        if boxes and not had:  # a mode starts: its tools are what you need next
            self._before_tool = self.page
            self.show_page("Tool")
        elif not boxes and self.page == "Tool":
            self.show_page(getattr(self, "_before_tool", "Lens"))


__all__ = ["SPLIT", "TABS", "SidePage", "Sidebar", "side_width"]
