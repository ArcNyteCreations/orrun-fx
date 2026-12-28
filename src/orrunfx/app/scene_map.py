# SPDX-License-Identifier: GPL-3.0-or-later
"""The Map drawer and the minimap: every object in the scene around you (owner priority 4, "Map has to work").

From the owner's "one stage" mockup (docs/plans/scene-map.md): Plan, Side and 3D views with their own camera
(dragging orbits the MAP, never the shot), a two-handle height slice, the Find filter, click to select, F (or a
double-click) flies the main view there, P peeks through the shot camera in a small inset. Objects are boxes and
brick points (owner card 2026-12-19), drawn by ``render/scene_map_draw.py``.

The minimap (owner 2026-12-19: "a minimap that can be opened when you don't want the full map") is a small Plan
card in the shot's corner with the same drawing; Shift+M shows it, its expand button opens the full Map.

The window gives both a :class:`MapSource`: how to get the proxies, the shot camera and the selection, and what
to do on select and fly. They redraw only while shown, and only when what they draw changed (a 5 Hz check).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..render import scene_map_draw as D
from . import theme
from ..scene import scene_map as SM

POLL_MS = 200
CLICK_SLOP = 4  # px a press may move and still be a click
MINIMAP_SPAN = 300.0  # m: a set wider than this shows the minimap as this much round the shot camera


@dataclass
class MapSource:
    """What the map reads and does. Every callable is cheap and runs on the UI thread."""

    proxies: Callable[[], list]  # the scene's proxies now (already the shown frame's positions)
    signature: Callable[[], tuple]  # changes whenever proxies() would (scene, frame, hidden)
    shot: Callable[[], dict | None] = lambda: None  # scene_map.shot_camera_of(...)
    selected: Callable[[], str | None] = lambda: None
    select: Callable[[str | None], None] = lambda name: None
    fly_to: Callable[[str], bool] = lambda name: False
    ground: Callable[[], float] = lambda: 0.0
    query: list = field(default_factory=lambda: [""])  # one shared Find text (the Find page and the map)
    slice: list = field(default_factory=lambda: [None])  # one shared height slice (lo, hi) or None
    place: Callable[[], None] = lambda: None  # puts the minimap where the shot has room (drawers move)
    terrain: Callable[[], Any] = lambda: None  # the scene's terrain.preview.Preview, None until one is ready


def _look(source: MapSource) -> tuple:
    """What changes the picture without changing the proxies: the selection, the shot camera, the Find text."""
    shot = source.shot()
    cam = None if shot is None else (*np.round(shot["eye"], 4), *np.round(shot["target"], 4), round(shot["fov"], 4))
    return source.selected(), cam, source.query[0], source.slice[0]


class MapCanvas(QWidget):
    """The map itself: draws, orbits/pans/zooms its own camera, picks."""

    picked = Signal(object)  # name or None (a click on empty ground)
    flyRequested = Signal(str)

    def __init__(self, source: MapSource, view: str = "plan", parent=None, compact: bool = False):
        super().__init__(parent)
        self.setObjectName("sceneMapCanvas")
        self.source = source
        self.cam = SM.MapCamera(view)
        self.compact = compact
        self.items: list = []
        self.shown: list = []  # after the slice
        self.matched: set | None = None
        self.hover: str | None = None
        self.peek = False
        self.framed = False  # fitted once to what it shows
        self.layer = "plan"  # the terrain picture Plan shows: plan, height or flow
        self.last_stats: dict = {}
        self.tool = None  # land_draw.CardPen: draws on the land in Plan while something is picked to draw on
        self._press = None
        self._last = None
        self._drawing = False
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setMinimumSize(120, 90)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    # -- data ------------------------------------------------------------------------------------------------
    @property
    def slice(self) -> tuple[float | None, float | None] | None:
        return self.source.slice[0]

    @slice.setter
    def slice(self, value) -> None:
        self.source.slice[0] = value

    def set_items(self, items: list) -> None:
        self.items = items
        self.apply_filters()
        if not self.framed and items:
            self.fit()

    def apply_filters(self) -> None:
        sliced = self.items if self.slice is None else SM.height_slice(self.items, *self.slice)
        self.shown = sliced
        q = SM.parse_query(self.source.query[0])
        self.matched = None if q.empty else {p.name for p in SM.matches(sliced, q)}
        self.update()

    def set_view(self, view: str) -> None:
        self.cam.set_view(view)
        self.fit()

    def fit(self) -> None:
        b = SM.bounds(self.shown or self.items)
        shot = self.source.shot()
        pv = self.source.terrain()
        if pv is not None and (self.compact or b is None):  # the Terrain card frames the whole terrain
            x0, y0, x1, y1 = pv.extent
            self.cam.fit((x0, y0, pv.hrange[0]), (x1, y1, pv.hrange[1]), max(1, self.width()),
                         max(1, self.height()), margin=0.94)
            self.framed = True
            self.update()
            return
        if b is not None:
            lo, hi = b
        elif shot is not None:
            lo, hi = shot["eye"], shot["eye"]
        else:
            return
        if shot is not None:
            lo, hi = np.minimum(lo, shot["eye"]), np.maximum(hi, shot["eye"])
            if self.compact and float(np.max((hi - lo)[:2])) > MINIMAP_SPAN:  # a big set: the area round the camera
                lo, hi = shot["eye"] - MINIMAP_SPAN / 2, shot["eye"] + MINIMAP_SPAN / 2
        if float(np.max(hi - lo)) < 1e-3:  # a single point (only the camera, before the land is ready): the area round it
            lo, hi = lo - MINIMAP_SPAN / 2, hi + MINIMAP_SPAN / 2
        self.cam.fit(lo, hi, max(1, self.width()), max(1, self.height()), margin=0.82)
        self.framed = True
        self.update()

    # -- drawing ---------------------------------------------------------------------------------------------
    def paintEvent(self, _e):
        p = QPainter(self)
        w, h = self.width(), self.height()
        n = len(self.items)
        title = None
        if not self.compact:
            title = f"{n:,} objects"
            if self.matched is not None:
                title += f" · {len(self.matched):,} found"
        opt = D.MapDraw(selected=self.source.selected(), hover=self.hover, matched=self.matched,
                        shot=self.source.shot(), slice=self.slice, ground=self.source.ground(), title=title,
                        compact=self.compact, grid=True, terrain=self.source.terrain(), layer=self.layer)
        self.last_stats = D.draw_map(p, w, h, self.cam, self.shown, opt)
        if not self.items:
            p.setPen(QColor(D.TEXT_DIM))
            p.drawText(QRectF(0, 0, w, h), Qt.AlignmentFlag.AlignCenter, "Nothing in the scene yet" if not self.compact else "")
        if self.tool is not None:
            self.tool.paint(p, w, h)
        if self.peek:
            self._draw_peek(p, w, h, opt)
        p.end()

    def peek_rect(self) -> QRectF:
        w, h = self.width(), self.height()
        pw = max(120.0, w * 0.38)
        ph = pw * 9 / 16
        return QRectF(w - pw - 8, h - ph - 8, pw, ph)

    def _draw_peek(self, p, w: int, h: int, opt) -> None:
        """P: a small view through the shot camera, drawn with the same proxies."""
        shot = opt.shot
        r = self.peek_rect()
        p.save()
        p.translate(r.topLeft())
        p.setClipRect(QRectF(0, 0, r.width(), r.height()))
        if shot is None:
            p.fillRect(QRectF(0, 0, r.width(), r.height()), QColor(D.BG))
            p.setPen(QColor(D.TEXT_DIM))
            p.drawText(QRectF(0, 0, r.width(), r.height()), Qt.AlignmentFlag.AlignCenter, "No shot camera")
        else:
            cam = D.PerspCamera(shot["eye"], shot["target"], shot["fov"])
            D.draw_map(p, int(r.width()), int(r.height()), cam, self.shown,
                       D.MapDraw(selected=opt.selected, matched=opt.matched, ground=opt.ground, compact=True,
                                 title="Peek · shot camera", hover=None))
        p.restore()
        p.setPen(QPen(QColor(D.SHOT), 1.2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(r)

    # -- mouse and keys --------------------------------------------------------------------------------------
    def mousePressEvent(self, e):
        if self.tool is not None and e.button() == Qt.MouseButton.LeftButton and not e.modifiers() and self.tool.press(e.position()):
            self._drawing = True
            e.accept()
            return
        self._press = self._last = e.position()
        self._button = e.button()
        e.accept()

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self.tool is not None and self._press is None and self.tool.move(pos, self._drawing):
            return
        if self._press is None:
            name = SM.pick(self.cam, self.shown, pos.x(), pos.y(), self.width(), self.height())
            if name != self.hover:
                self.hover = name
                self.update()
            return
        d = pos - self._last
        self._last = pos
        pan = (self._button != Qt.MouseButton.LeftButton or e.modifiers() & Qt.KeyboardModifier.ShiftModifier or self.cam.view != "3d")
        if pan:
            self.cam.pan(d.x(), d.y())  # Plan and Side: drag moves the map; 3D: Shift or the other buttons
        else:
            self.cam.orbit(d.x(), d.y())  # the MAP turns; the shot camera stays where it is
        self.update()

    def mouseReleaseEvent(self, e):
        if self._drawing:
            self._drawing = False
            if self.tool is not None:
                self.tool.release(e.position())
            return
        if self._press is None:
            return
        moved = (e.position() - self._press).manhattanLength() > CLICK_SLOP
        self._press = None
        if not moved and e.button() == Qt.MouseButton.LeftButton:
            pos = e.position()
            if self.peek and self.peek_rect().contains(pos):
                return
            self.click_at(pos.x(), pos.y())

    def click_at(self, x: float, y: float) -> str | None:
        name = SM.pick(self.cam, self.shown, x, y, self.width(), self.height())
        self.picked.emit(name)
        self.update()
        return name

    def mouseDoubleClickEvent(self, e):
        if self.tool is not None and self.tool.ready():
            if e.button() == Qt.MouseButton.LeftButton and not self.tool.pen.end_line():
                self.mousePressEvent(e)
            return
        name = SM.pick(self.cam, self.shown, e.position().x(), e.position().y(), self.width(), self.height())
        if name:
            self.picked.emit(name)
            self.flyRequested.emit(name)

    on_key: Callable[[int], bool] | None = None  # F, P and Home, handled by the panel round it

    def keyPressEvent(self, e):
        if self.on_key is not None and not e.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier) and self.on_key(e.key()):
            e.accept()
            return
        super().keyPressEvent(e)

    def wheelEvent(self, e):
        steps = e.angleDelta().y() / 120.0
        if steps:
            self.cam.zoom(1.2 ** steps, (e.position().x(), e.position().y()), self.width(), self.height())
            self.update()
        e.accept()

    def leaveEvent(self, e):
        if self.hover is not None:
            self.hover = None
            self.update()
        super().leaveEvent(e)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if not self.framed or self.compact:
            self.fit()


class RangeSlider(QWidget):
    """Two handles on one track: the height slice, lo..hi in metres over the scene's height."""

    changed = Signal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("mapSlice")
        self.setFixedHeight(22)
        self.setMinimumWidth(120)
        self.span = (0.0, 10.0)
        self.lo, self.hi = self.span
        self._drag = None
        self.setAccessibleName("Height Slice")

    def set_span(self, a: float, b: float) -> None:
        full = self.lo <= self.span[0] + 1e-9 and self.hi >= self.span[1] - 1e-9
        self.span = (float(a), float(max(b, a + 1e-3)))
        if full:
            self.lo, self.hi = self.span
        self.lo = float(np.clip(self.lo, *self.span))
        self.hi = float(np.clip(self.hi, self.lo, self.span[1]))
        self.update()

    def set_range(self, lo: float, hi: float) -> None:
        lo, hi = sorted((float(lo), float(hi)))
        self.lo, self.hi = float(np.clip(lo, *self.span)), float(np.clip(hi, *self.span))
        self.update()
        self.changed.emit(self.lo, self.hi)

    def full(self) -> bool:
        return self.lo <= self.span[0] + 1e-9 and self.hi >= self.span[1] - 1e-9

    def _x(self, v: float) -> float:
        a, b = self.span
        return 8 + (v - a) / (b - a) * (self.width() - 16)

    def _v(self, x: float) -> float:
        a, b = self.span
        return a + float(np.clip((x - 8) / max(1, self.width() - 16), 0, 1)) * (b - a)

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        y = self.height() / 2
        p.setPen(QPen(QColor(theme.TOKENS["bg.track"]), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(8, y), QPointF(self.width() - 8, y))
        p.setPen(QPen(QColor(D.CYAN), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(self._x(self.lo), y), QPointF(self._x(self.hi), y))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.TOKENS["text.value"]))
        for v in (self.lo, self.hi):
            p.drawEllipse(QPointF(self._x(v), y), 6, 6)
        p.end()

    def mousePressEvent(self, e):
        x = e.position().x()
        self._drag = "lo" if abs(x - self._x(self.lo)) <= abs(x - self._x(self.hi)) else "hi"
        self.mouseMoveEvent(e)

    def mouseMoveEvent(self, e):
        if self._drag is None:
            return
        v = self._v(e.position().x())
        if self._drag == "lo":
            self.set_range(min(v, self.hi), self.hi)
        else:
            self.set_range(self.lo, max(v, self.lo))

    def mouseReleaseEvent(self, e):
        self._drag = None


def _text_button(text: str, tip: str, checkable: bool = False) -> QPushButton:
    b = QPushButton(text)
    b.setToolTip(tip)
    b.setCheckable(checkable)
    b.setObjectName("mapButton")
    b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    return b


LEGEND = (("Drag", "orbit the map, not the shot"), ("Wheel", "zoom"), ("Click", "select; F flies there"),
          ("P", "peek through the shot camera"), ("Slice", "hide what is above or below"),
          ("Side", "elevation, for tall sets"))


class MapPanel(QWidget):
    """The Map drawer's body: views, height slice, Find box, fly/peek/fit, the canvas, and the key legend."""

    def __init__(self, source: MapSource, on_minimap: Callable[[], None] | None = None, parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        self.source = source
        self._sig = self._lk = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)
        head = QHBoxLayout()
        self.count_label = QLabel("0 objects")
        self.count_label.setObjectName("faint")
        head.addWidget(QLabel("Scene Map"))
        head.addStretch(1)
        head.addWidget(self.count_label)
        lay.addLayout(head)
        row = QHBoxLayout()
        row.setSpacing(4)
        self.map_view_buttons: dict[str, QPushButton] = {}
        for key, text, tip in (("plan", "Plan", "From above"), ("side", "Side", "Elevation, for tall sets"),
                               ("3d", "3D", "Its own orbit view: drag turns the map, never the shot")):
            b = _text_button(text, tip, checkable=True)
            b.clicked.connect(lambda _=False, k=key: self.set_view(k))
            row.addWidget(b)
            self.map_view_buttons[key] = b
        lay.addLayout(row)
        sl = QHBoxLayout()
        sl.addWidget(QLabel("Height Slice"))
        sl.addStretch(1)
        self.slice_label = QLabel("all")
        sl.addWidget(self.slice_label)
        lay.addLayout(sl)
        self.slice = RangeSlider()
        self.slice.changed.connect(self._slice_changed)
        lay.addWidget(self.slice)
        self.find_edit = QLineEdit()
        self.find_edit.setPlaceholderText("Find: name  type:debris  near:Pod,20  above:10")
        self.find_edit.setClearButtonEnabled(True)
        self.find_edit.setToolTip("Find filters: words match names; type:<kind>, near:<name>[,meters], above:, below:."
                                  " The Find page uses the same filter")
        self.find_edit.textChanged.connect(self.set_query)
        lay.addWidget(self.find_edit)
        self.canvas = MapCanvas(source, "plan")
        self.canvas.picked.connect(self._picked)
        self.canvas.flyRequested.connect(self.fly)
        lay.addWidget(self.canvas, 1)
        act = QHBoxLayout()
        act.setSpacing(4)
        self.fly_btn = _text_button("Fly to  F", "Fly the main view to the selected object (double-click does it too)")
        self.fly_btn.clicked.connect(lambda: self.fly(self.source.selected()))
        self.peek_btn = _text_button("Peek  P", "A small view through the shot camera", checkable=True)
        self.peek_btn.toggled.connect(self.set_peek)
        self.fit_btn = _text_button("Fit", "Show the whole scene  (Home)")
        self.fit_btn.clicked.connect(self.canvas.fit)
        self.minimap_btn = _text_button("Minimap", "A small map in the shot's corner instead  (Shift+M)")
        self.minimap_btn.clicked.connect(lambda: on_minimap() if on_minimap else None)
        for b in (self.fly_btn, self.peek_btn, self.fit_btn, self.minimap_btn):
            act.addWidget(b)
        lay.addLayout(act)
        self.legend = QLabel("  ·  ".join(f"<b>{k}</b> {v}" for k, v in LEGEND) +
                             "<br>Each object is a few boxes that follow its shape, plus brick points; never full meshes, so a town stays fast.")
        self.legend.setObjectName("faint")
        self.legend.setWordWrap(True)
        lay.addWidget(self.legend)
        self.map_view_buttons["plan"].setChecked(True)
        self.timer = QTimer(self)
        self.timer.setInterval(POLL_MS)
        self.timer.timeout.connect(self.refresh)

    def showEvent(self, e):
        super().showEvent(e)
        self.timer.start()  # polls only while shown

    def hideEvent(self, e):
        self.timer.stop()
        super().hideEvent(e)

    # -- state -----------------------------------------------------------------------------------------------
    def set_view(self, view: str) -> None:
        for k, b in self.map_view_buttons.items():
            b.setChecked(k == view)
        self.canvas.set_view(view)

    def set_query(self, text: str) -> None:
        self.source.query[0] = text
        if self.find_edit.text() != text:
            self.find_edit.setText(text)
        self.canvas.apply_filters()
        self._count()

    def set_peek(self, on: bool) -> None:
        self.canvas.peek = bool(on)
        if self.peek_btn.isChecked() != bool(on):
            self.peek_btn.setChecked(bool(on))
        self.canvas.update()

    def _slice_changed(self, lo: float, hi: float) -> None:
        full = self.slice.full()
        self.canvas.slice = None if full else (lo, hi)
        self.slice_label.setText("all" if full else f"{lo:,.0f} – {hi:,.0f} m" if hi - lo >= 10 else
                                 f"{lo:,.1f} – {hi:,.1f} m")
        self.canvas.apply_filters()
        self._count()

    def set_slice(self, lo: float | None, hi: float | None) -> None:
        a, b = self.slice.span
        self.slice.set_range(a if lo is None else lo, b if hi is None else hi)

    def _picked(self, name) -> None:
        self.source.select(name)
        self.canvas.update()

    def fly(self, name: str | None) -> bool:
        return bool(name) and bool(self.source.fly_to(name))

    def _count(self) -> None:
        n = len(self.canvas.items)
        txt = f"{n:,} objects"
        if self.canvas.matched is not None:
            txt = f"{len(self.canvas.matched):,} of {n:,}"
        self.count_label.setText(txt)

    def refresh(self, force: bool = False) -> None:
        """Re-read the scene when it (or the frame, or what is hidden) changed; redraw the shot camera and the
        selection when they move. Nothing while the drawer is closed."""
        if not self.isVisible() and not force:
            return
        sig = self.source.signature()
        if force or sig != self._sig:
            self._sig = sig
            items = self.source.proxies()
            b = SM.bounds(items)
            if b is not None:
                self.slice.set_span(min(float(b[0][2]), self.source.ground()), float(b[1][2]))
            self.canvas.set_items(items)
            self._count()
            self._lk = None
        look = _look(self.source)
        if look != getattr(self, "_lk", None):
            if self._lk is not None and look[2] != self._lk[2] and self.find_edit.text() != look[2]:
                self.find_edit.setText(look[2])  # typed on the Find page
            self._lk = look
            self.canvas.apply_filters()
            self._count()

    def keyPressEvent(self, e):
        if self.handle_key(e.key()):
            e.accept()
            return
        super().keyPressEvent(e)

    def handle_key(self, key) -> bool:
        if key == Qt.Key.Key_F:
            self.fly(self.source.selected())
        elif key == Qt.Key.Key_P:
            self.set_peek(not self.canvas.peek)
        elif key == Qt.Key.Key_Home:
            self.canvas.fit()
        else:
            return False
        return True


class MiniMap(QWidget):
    """A small Plan map in the shot's corner. Click selects, double-click flies, the expand button opens the
    full Map drawer, the cross hides it (Shift+M brings it back)."""

    W, H = 232, 168

    def __init__(self, source: MapSource, on_expand: Callable[[], None], on_hide: Callable[[], None], parent=None):
        super().__init__(parent)
        self.setObjectName("miniMap")
        self.source = source
        self._sig = self._lk = None
        self.setFixedSize(self.W, self.H)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(f"#miniMap {{ background: {theme.TOKENS['bg.stage']}; border: 1px solid {theme.TOKENS['panel.edge']}; }}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(0)
        bar = QHBoxLayout()
        bar.setContentsMargins(8, 2, 2, 0)
        t = QLabel("MAP")
        t.setStyleSheet(f"color: {theme.TOKENS['text.tertiary']}; font-size: 8pt; letter-spacing: 1px;")
        bar.addWidget(t)
        bar.addStretch(1)
        self.minimap_open_btn = QToolButton()
        self.minimap_open_btn.setText("⤢")
        self.minimap_open_btn.setToolTip("Open the full Map  (Ctrl+M)")
        self.minimap_open_btn.clicked.connect(on_expand)
        self.minimap_hide_btn = QToolButton()
        self.minimap_hide_btn.setText("×")
        self.minimap_hide_btn.setToolTip("Hide the minimap  (Shift+M)")
        self.minimap_hide_btn.clicked.connect(on_hide)
        for b in (self.minimap_open_btn, self.minimap_hide_btn):
            b.setAutoRaise(True)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setFixedSize(20, 18)
            bar.addWidget(b)
        lay.addLayout(bar)
        self.canvas = MapCanvas(source, "plan", compact=True)
        self.canvas.picked.connect(lambda n: (self.source.select(n), self.canvas.update()))
        self.canvas.flyRequested.connect(self.source.fly_to)
        lay.addWidget(self.canvas, 1)
        self.timer = QTimer(self)
        self.timer.setInterval(POLL_MS)
        self.timer.timeout.connect(self.refresh)

    def showEvent(self, e):
        super().showEvent(e)
        self.refresh(force=True)
        self.timer.start()

    def hideEvent(self, e):
        self.timer.stop()
        super().hideEvent(e)

    def refresh(self, force: bool = False) -> None:
        if not self.isVisible() and not force:
            return
        self.source.place()  # drawers open and close, the window resizes: keep to the free shot
        sig = self.source.signature()
        if force or sig != self._sig:
            self._sig = sig
            self.canvas.set_items(self.source.proxies())
            self.canvas.fit()
            self._lk = None
        look = _look(self.source)
        if look != getattr(self, "_lk", None):
            if self._lk is not None and look[1] != self._lk[1]:
                self.canvas.fit()  # it follows the shot camera
            self._lk = look
            self.canvas.apply_filters()


MAP_CARD_MODES = (("plan", "PLAN", "From above"), ("side", "SIDE", "Elevation"),
                  ("height", "HEIGHT", "Shaded by height"), ("flow", "FLOW", "Where water runs"))
MAP_CARD_OFF = "Needs a terrain: add a Terrain node in the Node Editor ({what} reads its heightfield)"
MAP_CARD_TERRAIN = ("height", "flow")  # the modes that need a terrain


class MapCard(QWidget):
    """The Terrain bench's map (bible v3 section 7): an inset card at the top right of the shot with PLAN /
    SIDE / HEIGHT / FLOW. PLAN shows the terrain lit by its materials, SIDE its silhouette; HEIGHT and FLOW need a
    terrain and stay off (saying why) until the scene has one. Click selects, double-click flies, the expand button opens the full Map."""

    def __init__(self, source: MapSource, on_expand: Callable[[], None], parent=None, land=None):
        """``land``: (land_draw.Pen, land_draw.MapLook, frame_of) to draw on the land with."""
        super().__init__(parent)
        from .stage.components import PanelFrame

        self.setObjectName("mapCard")
        self.source = source
        self._sig = None
        self.frame = PanelFrame(self)
        lay = QVBoxLayout(self.frame)
        lay.setContentsMargins(12, 8, 12, 12)
        lay.setSpacing(4)
        bar = QHBoxLayout()
        bar.setSpacing(2)
        self.mode_buttons: dict[str, QToolButton] = {}
        for key, text, tip in MAP_CARD_MODES:
            b = QToolButton()
            b.setObjectName("mapCardMode")
            b.setText(text)
            b.setCheckable(True)
            b.setAutoRaise(True)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, k=key: self.set_mode(k))
            bar.addWidget(b)
            self.mode_buttons[key] = b
        bar.addStretch(1)
        self.expand_btn = QToolButton()
        self.expand_btn.setObjectName("mapCardExpand")
        self.expand_btn.setText("⤢")
        self.expand_btn.setToolTip("Open the full Map  (Ctrl+M)")
        self.expand_btn.setAutoRaise(True)
        self.expand_btn.clicked.connect(on_expand)
        bar.addWidget(self.expand_btn)
        lay.addLayout(bar)
        self.canvas = MapCanvas(source, "plan", compact=True)
        self.canvas.picked.connect(lambda n: (self.source.select(n), self.canvas.update()))
        self.canvas.flyRequested.connect(self.source.fly_to)
        lay.addWidget(self.canvas, 1)
        self.land_bar = None
        if land is not None:
            from .land_draw import CardPen, LandBar

            self.canvas.tool = CardPen(self.canvas, *land)
            self.land_bar = LandBar(land[0], compact=True)
            lay.addWidget(self.land_bar)
            land[0].changed.connect(self._land_changed)
            self._land_changed()
        self.mode = "plan"
        self.mode_buttons["plan"].setChecked(True)
        self._terrain_key = None
        self._sync_terrain_modes()
        self.timer = QTimer(self)
        self.timer.setInterval(POLL_MS)
        self.timer.timeout.connect(self.refresh)

    def _land_changed(self) -> None:
        """The drawing row shows once there is something to draw on; picking something turns the card to Plan."""
        from .land_draw import targets

        if self.land_bar is None:
            return
        pen = self.land_bar.pen
        self.land_bar.setVisible(bool(targets(pen.graph_of())))
        if pen.on() and getattr(self, "mode", "plan") == "side":
            self.set_mode("plan")
        self.canvas.update()

    def set_mode(self, mode: str) -> None:
        if not self.mode_buttons[mode].isEnabled():
            return
        self.mode = mode
        for k, b in self.mode_buttons.items():
            b.setChecked(k == mode)
        self.canvas.layer = mode if mode in MAP_CARD_TERRAIN else "plan"
        self.canvas.set_view("side" if mode == "side" else "plan")

    def _sync_terrain_modes(self) -> None:
        """HEIGHT and FLOW on only while there is a terrain; falls back to PLAN when it goes."""
        has = self.source.terrain() is not None
        for key, text, tip in MAP_CARD_MODES:
            if key in MAP_CARD_TERRAIN:
                b = self.mode_buttons[key]
                b.setEnabled(has)
                b.setToolTip(tip if has else MAP_CARD_OFF.format(what=text))
        if not has and self.mode in MAP_CARD_TERRAIN:
            self.set_mode("plan")

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.frame.setGeometry(self.rect())

    def showEvent(self, e):
        super().showEvent(e)
        self.refresh(force=True)
        self.timer.start()

    def hideEvent(self, e):
        self.timer.stop()
        super().hideEvent(e)

    def refresh(self, force: bool = False) -> None:
        if not self.isVisible() and not force:
            return
        sig = self.source.signature()
        pv = self.source.terrain()
        key = None if pv is None else pv.key
        if force or sig != self._sig or key != self._terrain_key:
            self._sig, self._terrain_key = sig, key
            self._sync_terrain_modes()
            self.canvas.set_items(self.source.proxies())
            self.canvas.fit()
        self.canvas.apply_filters()
