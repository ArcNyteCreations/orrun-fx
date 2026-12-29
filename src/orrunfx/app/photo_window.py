# SPDX-License-Identifier: GPL-3.0-or-later
"""The Photo window (docs/PHOTO.md): match a camera to a photo and lay what is traced in the photo on the land.

Left the photo, right the land as the camera sees it now. Everything is done by the photo commands (core/photo_commands.py), so each
step is one undo step and saves with the scene. The slow parts run beside the app first; the command then finds them done."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPainterPath, QPen, QPolygonF, QShortcut, QStandardItemModel
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..core.photo_commands import NODE, PHOTO_READS, data_of
from ..photo import models
from .theme import TOKENS
from .ui_results import UiResults
from .widgets import box_up, section_head
from .widgets import RealSpinBox, WholeSpinBox

PHOTOS = "Pictures (*.jpg *.jpeg *.png *.tif *.tiff *.webp *.bmp)"
SLOP = 4  # px a press may move and still be a click
DOT = 7  # px, a point's radius
SHOW = 900  # px, the longer side of the land's picture
RINGS = ("state.cooking", "axis.z", "axis.y", "axis.x", "solver.fluid", "pipe.poly")
TOOLS = (("look", "Look", "Drag to move the photo, wheel to zoom"),
         ("point", "Points", "Click a place in the photo, then the same place on the land. Drag a point to move it, right-click to remove it"),
         ("x", "X Lines", "Drag along something in the photo that runs along the scene's X axis; two or more lines"),
         ("y", "Y Lines", "Drag along something in the photo that runs along the scene's Y axis; two or more lines"),
         ("z", "Z Lines", "Drag from low to high along something upright; two or more lines"),
         ("origin", "Origin", "Click where the scene's origin is in the photo (for lines without points)"),
         ("length", "Known Length", "Drag along something of known size that starts on an axis through the origin"))  # fmt: skip


def ink(name: str) -> QColor:
    return QColor(TOKENS[name])


class Sheet(QWidget):
    """A picture to zoom and move, with points, lines and outlines on it. Places are pixels of the photo."""

    clicked = Signal(float, float, bool)  # and whether Shift or Alt was held: leave this out
    dragged = Signal(float, float, float, float)
    looped = Signal(list)  # [[x, y], ...] drawn round something
    moved = Signal(int, float, float)  # a point let go somewhere else
    removed = Signal(int)
    turned = Signal()

    def __init__(self, name: str, parent=None):
        super().__init__(parent)
        self.setAccessibleName(name)
        self.size_px = (0, 0)  # the photo's, whatever the picture's own is
        self.message = ""
        self.points: list[tuple[float, float, str]] = []  # x, y, what is written beside it
        self.pending: tuple[float, float] | None = None
        self.lines: list[tuple[str, tuple, tuple]] = []  # token, from, to
        self.clicks: list[list] = []
        self.rings: list[tuple[str, QPainterPath, bool]] = []  # token, outline, whether it is the picked one
        self.drags = ""  # "line", "box" or "loop": what a left drag makes
        self._trail: list[QPointF] = []
        self.points_move = False
        self.zoom, self.middle = 1.0, np.array([0.5, 0.5])
        self._image: QImage | None = None
        self._press: QPointF | None = None
        self._last = QPointF()
        self._button = Qt.MouseButton.NoButton
        self._moving, self._held = False, -1
        self.setMinimumSize(240, 200)
        self.setMouseTracking(False)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def show_picture(self, rgb: np.ndarray | None, size: tuple[int, int], message: str = "") -> None:
        self.message = message
        if size != self.size_px:
            self.size_px, self.zoom, self.middle = size, 1.0, np.array([0.5, 0.5])
        if rgb is None:
            self._image = None
        else:
            a = np.ascontiguousarray(rgb)
            self._image = QImage(a.data, a.shape[1], a.shape[0], 3 * a.shape[1], QImage.Format.Format_RGB888).copy()
        self.update()

    # -- where things are -------------------------------------------------------------------------------------------------
    def scale(self) -> float:
        w, h = self.size_px
        return self.zoom * min(self.width() / max(w, 1), self.height() / max(h, 1))

    def to_screen(self, x: float, y: float) -> QPointF:
        k, (w, h) = self.scale(), self.size_px
        return QPointF(self.width() / 2 + (x - self.middle[0] * w) * k, self.height() / 2 + (y - self.middle[1] * h) * k)

    def to_photo(self, p) -> tuple[float, float]:
        k, (w, h) = max(self.scale(), 1e-9), self.size_px
        return (p.x() - self.width() / 2) / k + self.middle[0] * w, (p.y() - self.height() / 2) / k + self.middle[1] * h

    def inside(self, x: float, y: float) -> bool:
        return self._image is not None and 0 <= x <= self.size_px[0] and 0 <= y <= self.size_px[1]

    def point_at(self, p) -> int:
        near = [(self.to_screen(x, y) - p).manhattanLength() for x, y, _s in self.points]
        i = int(np.argmin(near)) if near else -1
        return i if near and near[i] < 2 * DOT else -1

    # -- drawing ----------------------------------------------------------------------------------------------------------
    def paintEvent(self, _e):
        p = QPainter(self)
        p.fillRect(self.rect(), ink("bg.track"))
        if self._image is None:
            p.setPen(ink("text.dim"))
            p.drawText(self.rect().adjusted(16, 16, -16, -16), int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap), self.message)
            return
        k = self.scale()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, k < 3)
        p.drawImage(QRectF(self.to_screen(0, 0), self.to_screen(*self.size_px)), self._image)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        for token, path, picked in self.rings:
            p.save()
            p.translate(self.to_screen(0, 0))
            p.scale(k, k)
            pen = QPen(ink(token), 2.0 if picked else 1.0)
            pen.setCosmetic(True)
            p.setPen(pen)
            if picked:
                fill = ink(token)
                fill.setAlpha(60)
                p.setBrush(fill)
            p.drawPath(path)
            p.restore()
        p.setBrush(Qt.BrushStyle.NoBrush)
        for token, a, b in self.lines:
            p.setPen(QPen(ink(token), 2.0))
            p.drawLine(self.to_screen(*a), self.to_screen(*b))
            p.drawEllipse(self.to_screen(*b), 3.0, 3.0)
        for x, y, on in self.clicks:
            at = self.to_screen(x, y)
            p.setPen(QPen(ink("bg.app"), 1.0))
            p.setBrush(ink("axis.y" if on else "axis.x"))
            p.drawEllipse(at, 5.0, 5.0)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for i, (x, y, said) in enumerate(self.points):
            if i == self._held and self._moving:
                x, y = self.to_photo(self._last)
            self._dot(p, x, y, said, "state.cooking")
        if self.pending is not None:
            self._dot(p, *self.pending, "?", "text.hi")
        if self._press is not None and self._moving and self.drags and self._button == Qt.MouseButton.LeftButton and self._held < 0:
            p.setPen(QPen(ink("text.hi"), 1.0, Qt.PenStyle.DashLine))
            if self.drags == "box":
                p.drawRect(QRectF(self._press, self._last).normalized())
            elif self.drags == "loop":
                p.drawPolygon(QPolygonF(self._trail))
            else:
                p.drawLine(self._press, self._last)

    def _dot(self, p: QPainter, x: float, y: float, said: str, token: str) -> None:
        at = self.to_screen(x, y)
        p.setPen(QPen(ink(token), 2.0))
        p.drawEllipse(at, DOT, DOT)
        p.drawPoint(at)
        p.drawText(at + QPointF(DOT + 2, 4 - DOT), said)

    # -- the mouse ----------------------------------------------------------------------------------------------------------
    def mousePressEvent(self, e):
        if self._image is None:
            return
        self._press = self._last = e.position()
        self._trail = [e.position()]
        self._button, self._moving = e.button(), False
        self._held = self.point_at(e.position()) if self.points_move and e.button() == Qt.MouseButton.LeftButton else -1

    def mouseMoveEvent(self, e):
        if self._press is None:
            return
        if not self._moving and (e.position() - self._press).manhattanLength() <= SLOP:
            return
        d, self._last = e.position() - self._last, e.position()
        self._trail.append(e.position())
        self._moving = True
        if self._held < 0 and not (self.drags and self._button == Qt.MouseButton.LeftButton):
            k = max(self.scale(), 1e-9)
            self.middle = np.clip(self.middle - [d.x() / k / self.size_px[0], d.y() / k / self.size_px[1]], 0.0, 1.0)
            self.turned.emit()
        self.update()

    def mouseReleaseEvent(self, e):
        if self._press is None:
            return
        a, b, held, moving = self._press, e.position(), self._held, self._moving
        self._press, self._held, self._moving = None, -1, False
        x, y = self.to_photo(b)
        if self._button == Qt.MouseButton.LeftButton:
            if held >= 0:
                if moving and self.inside(x, y) and held < len(self.points):  # an undo may have taken it meanwhile
                    self.moved.emit(held, x, y)
            elif moving:
                if self.drags == "loop":
                    w, h = self.size_px
                    ring = [self.to_photo(q) for q in self._trail]
                    self.looped.emit([[float(np.clip(u, 0, w)), float(np.clip(v, 0, h))] for u, v in ring])
                elif self.drags:
                    self.dragged.emit(*self.to_photo(a), x, y)
            elif self.inside(x, y):
                self.clicked.emit(x, y, bool(e.modifiers() & (Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.AltModifier)))
        elif self._button == Qt.MouseButton.RightButton and not moving:
            i = self.point_at(b)
            if i >= 0 and self.points_move:
                self.removed.emit(i)
        self.update()

    def wheelEvent(self, e):
        steps = e.angleDelta().y() / 120.0
        if self._image is None or not steps:
            return
        x, y = self.to_photo(e.position())
        self.zoom = float(np.clip(self.zoom * 1.25**steps, 0.5, 60.0))
        x1, y1 = self.to_photo(e.position())
        self.middle = np.clip(self.middle + [(x - x1) / self.size_px[0], (y - y1) / self.size_px[1]], 0.0, 1.0)  # what is under the mouse stays there
        self.turned.emit()
        self.update()
        e.accept()

    def fit(self) -> None:
        self.zoom, self.middle = 1.0, np.array([0.5, 0.5])
        self.turned.emit()
        self.update()


def _path(rings) -> QPainterPath:
    out = QPainterPath()
    out.setFillRule(Qt.FillRule.OddEvenFill)
    for r in rings:
        out.addPolygon(QPolygonF([QPointF(x, y) for x, y in r]))
        out.closeSubpath()
    return out


def _spin(name: str, lo: float, hi: float, value: float, tip: str, suffix: str = "", places: int = 1, step: float = 1.0) -> QDoubleSpinBox:
    s = RealSpinBox()
    s.setObjectName(name)
    s.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)  # as everywhere: the theme leaves no room for them
    s.setRange(lo, hi)
    s.setDecimals(places)
    s.setSingleStep(step)
    s.setValue(value)
    s.setSuffix(suffix)
    s.setToolTip(tip)
    s.setKeyboardTracking(False)
    return s


class PhotoWindow(QWidget):
    """``win`` is the main window: its engine holds the photo and its queue runs the commands."""

    def __init__(self, win):
        super().__init__(win, Qt.WindowType.Window)
        self.win = win
        self.setObjectName("photoWindow")
        self.setWindowTitle("Photo")
        self.resize(1440, 840)
        self.results = UiResults(self, "photo")
        self.photo = ""  # the Camera Match node shown
        self.tool = "look"
        self.outline = ""  # the outline being worked on
        self.fresh: tuple[str, list] | None = None  # (outline, its clicks) while they differ from what the scene holds
        self.pending_px: tuple[float, float] | None = None
        self.pending_at: list[float] | None = None
        self.busy = 0
        self._land: tuple | None = None  # (table, camera) of the picture on the right
        self._shown: dict[str, object] = {}  # what each side's picture was made from
        self._paths: dict[str, tuple] = {}
        lay = QVBoxLayout(self)
        lay.addLayout(self._top())
        self.prompt = QLabel()
        self.prompt.setWordWrap(True)
        lay.addWidget(self.prompt)
        mid = QHBoxLayout()
        self.sheet, self.land = Sheet("Photo"), Sheet("The land through the camera")
        for s in (self.sheet, self.land):
            mid.addWidget(s, 3)
        self.sheet.clicked.connect(self._photo_click)
        self.sheet.dragged.connect(self._photo_drag)
        self.sheet.moved.connect(self._point_moved)
        self.sheet.removed.connect(self._point_removed)
        self.land.clicked.connect(self._land_click)
        self.sheet.turned.connect(lambda: self._follow(self.sheet, self.land))
        self.land.turned.connect(lambda: self._follow(self.land, self.sheet))
        self.tabs = QTabWidget()
        self.tabs.setObjectName("photoTabs")
        self.tabs.setFixedWidth(340)
        for page, word in ((self._camera_tab(), "Camera"), (self._trace_tab(), "Trace")):
            area = QScrollArea()
            area.setWidgetResizable(True)
            area.setWidget(page)
            self.tabs.addTab(area, word)
        self.tabs.currentChanged.connect(lambda _i: self.reload())
        mid.addWidget(self.tabs)
        lay.addLayout(mid, 1)
        self.said = QLabel()
        self.said.setObjectName("photoSaid")
        self.said.setWordWrap(True)
        lay.addWidget(self.said)
        for keys, act in ((QKeySequence.StandardKey.Undo, win.act_undo), (QKeySequence.StandardKey.Redo, win.act_redo), (QKeySequence.StandardKey.Save, win.act_save_quick)):
            QShortcut(QKeySequence(keys), self).activated.connect(act.trigger)  # the main window's keys don't reach a second window
        self.pick_tool("look")
        self.reload()

    # -- building -----------------------------------------------------------------------------------------------------------
    def _button(self, text: str, name: str, tip: str, run, check: bool = False) -> QPushButton:
        b = QPushButton(text)
        b.setObjectName(name)
        b.setToolTip(tip)
        b.setCheckable(check)
        b.clicked.connect(lambda _=False: run())
        return b

    def _top(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self.picker = QComboBox()
        self.picker.setAccessibleName("Photo")
        self.picker.activated.connect(lambda _i: self.show_photo(self.picker.currentData()))
        self.open_btn = self._button("Open Photo…", "photoOpen", "Bring in a photo; a camera is made for it and the photo shows behind the view", self.open_photo)
        self.shows = QComboBox()
        self.shows.setAccessibleName("Contains")
        for word, what in (("Photo", "photo"), ("Depth", "depth"), ("Terrain Over Photo", "both")):
            self.shows.addItem(word, what)
        self.shows.setToolTip("Depth: how near each place is, white is near. Terrain Over Photo: judge the match by how the land's folds lie on the photo")
        self.shows.activated.connect(lambda _i: self.reload())
        self.fit_btn = self._button("Fit", "photoFit", "The whole photo", lambda: self.sheet.fit())
        self.photo_undo_btn = self._button("Undo", "photoUndo", "Undo (Ctrl+Z)", lambda: self.win.act_undo.trigger())
        self.photo_redo_btn = self._button("Redo", "photoRedo", "Redo", lambda: self.win.act_redo.trigger())
        self.models_btn = self._button("Get Photo Models…", "photoModels", "SAM 2.1 traces what you click, Depth Anything finds the sky and what stands in front (430 MB, run on this computer)",
                                       lambda: self.win.show_components())
        for x in (self.picker, self.open_btn, self.shows, self.fit_btn, self.photo_undo_btn, self.photo_redo_btn, self.models_btn):
            row.addWidget(x)
        row.addStretch(1)
        return row

    def _camera_tab(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.addWidget(section_head("Points and Lines"))
        g = QGridLayout()
        self.tools: dict[str, QPushButton] = {}
        for i, (key, word, tip) in enumerate(TOOLS):
            self.tools[key] = self._button(word, f"photoTool_{key}", tip, lambda key=key: self.pick_tool(key), True)
            g.addWidget(self.tools[key], i // 2, i % 2)
        self.view_btn = self._button("Pick in Main View", "photoPickView", "The next click in the main window's view is the scene's side of the point: an object's corner, a character", self.pick_in_view)
        g.addWidget(self.view_btn, len(TOOLS) // 2, 1)
        v.addLayout(g)
        self.metres = _spin("photoMetres", 0.001, 1e6, 1.0, "How long the known length is", " m", 3)
        self.along = QComboBox()
        self.along.setAccessibleName("Along")
        for a in "XYZ":
            self.along.addItem(f"Along {a}", a.lower())
        row = QHBoxLayout()
        row.addWidget(self.metres)
        row.addWidget(self.along)
        self.length_row = QWidget()
        self.length_row.setLayout(row)
        row.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.length_row)
        self.known = QListWidget()
        self.known.setObjectName("photoKnown")
        self.known.setAccessibleName("Points and Lines")
        self.known.setMinimumHeight(120)
        self.known.currentRowChanged.connect(lambda _i: self._show_weight())
        v.addWidget(self.known, 1)
        self.weight = _spin("photoWeight", 0.0, 100.0, 1.0, "How much the picked point counts: 0 leaves it out, 1 as usual", "", 2, 0.1)
        self.weight.setPrefix("Weight ")
        self.weight.valueChanged.connect(self._weigh)
        v.addWidget(self.weight)
        row = QHBoxLayout()
        row.addWidget(self._button("Remove", "photoForget", "Forget the picked point or line", self.forget))
        row.addWidget(self._button("Clear", "photoClear", "Clears all points and lines", lambda: self._send("photo_known", points=[], lines=[], zero=[], length={})))
        v.addLayout(row)
        v.addWidget(section_head("Refine"))
        self.refine: dict[str, QCheckBox] = {}
        for word, key, on, tip in (("Focal Length", "focal length", True, "Finds the lens too"), ("Optical Center", "optical center", False, "For a cropped or shifted photo; needs more points"),
                                   ("Radial Distortion", "distortion", False, "For a lens that bends straight lines; needs points near the corners")):
            c = QCheckBox(word)
            c.setObjectName(f"photoRefine_{key.partition(' ')[0]}")
            c.setChecked(on)
            c.setToolTip(tip)
            self.refine[key] = c
            v.addWidget(c)
        v.addWidget(section_head("Terrain"))
        self.skyline = QCheckBox("Match the Skyline")
        self.skyline.setToolTip("Turns the camera until the terrain ends where the photo's sky begins. An outline named Sky is used when there is one")
        self.around = QCheckBox("Try Every Direction")
        self.around.setToolTip("When you know where the photo was taken but not which way it looks")
        self.shore = QComboBox()
        self.shore.setAccessibleName("Shoreline")
        self.shore.setToolTip("The outline of a lake or the sea: its edge is matched to the terrain's level ground or water")
        self.may_move = QCheckBox("Camera May Move")
        self.may_move.setChecked(True)
        self.may_move.setToolTip("Off keeps it exactly where it stands")
        self.near = _spin("photoNear", 0.01, 1e5, 30.0, "How well the camera's place is known, when it goes by the land", " m")
        self.near.setPrefix("Within ")
        for x in (self.skyline, self.around, self.shore, self.may_move, self.near):
            v.addWidget(x)
        self.solve_btn = self._button("Solve Camera", "photoSolve", "Finds the camera that took the photo and sets it", self.solve)
        box_up(v)
        v.addWidget(self.solve_btn)
        return page

    def _trace_tab(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.addWidget(section_head("Outlines"))
        self.outlines = QListWidget()
        self.outlines.setObjectName("photoOutlines")
        self.outlines.setAccessibleName("Outlines")
        self.outlines.setMinimumHeight(96)
        self.outlines.itemClicked.connect(lambda it: self.pick_outline(it.data(Qt.ItemDataRole.UserRole)))
        v.addWidget(self.outlines, 1)
        row = QHBoxLayout()
        self.outline_name = QLineEdit()
        self.outline_name.setObjectName("photoOutlineName")
        self.outline_name.setPlaceholderText("Outline Type…")
        self.outline_name.setMaxLength(60)
        row.addWidget(self.outline_name, 1)
        row.addWidget(self._button("New", "photoNewOutline", "Start another outline", self.new_outline))
        row.addWidget(self._button("Remove", "photoRemoveOutline", "Forget this outline; what it laid on the land stays", self.remove_outline))
        v.addLayout(row)
        v.addWidget(section_head("Trace"))
        g = QGridLayout()
        self.ways: dict[str, QPushButton] = {}
        for i, (key, word, tip) in enumerate((("click", "Click", "Click the thing; Shift+click what doesn't belong"), ("box", "Box", "Drag a box round the thing"),
                                              ("colour", "Same Color", "Click places of one look: everything like them is taken, all over the photo"))):
            self.ways[key] = self._button(word, f"photoWay_{key}", tip, lambda key=key: self.pick_way(key), True)
            g.addWidget(self.ways[key], 0, i)
        v.addLayout(g)
        self.part = QComboBox()
        self.part.setAccessibleName("Size")
        for word, key in (("Size: Auto", "auto"), ("Size: Part", "small"), ("Size: Medium", "medium"), ("Size: Whole", "large")):
            self.part.addItem(word, key)
        self.part.setToolTip("A click may mean a part of a thing or the whole")
        self.part.activated.connect(lambda _i: self.trace_again())
        self.reach = _spin("photoReach", 0.02, 0.5, 0.12, "How unlike the clicked places the color may be", "", 2, 0.01)
        self.reach.setPrefix("Range ")
        self.reach.valueChanged.connect(lambda _v: self.trace_again())
        self.smallest = WholeSpinBox()
        self.smallest.setObjectName("photoSmallest")
        self.smallest.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        self.smallest.setRange(0, 1_000_000)
        self.smallest.setValue(20)
        self.smallest.setPrefix("No patches under ")
        self.smallest.setSuffix(" px")
        self.smallest.setKeyboardTracking(False)
        self.smallest.valueChanged.connect(lambda _v: self.trace_again())
        for x in (self.part, self.reach, self.smallest):
            v.addWidget(x)
        self.cuts: set[str] = set()
        self.cut_btn = QPushButton("Leave Out: None")
        self.cut_btn.setObjectName("photoCuts")
        self.cut_btn.setToolTip("Outlines to cut out of this one: trace nearby bushes, then leave them out of the snow")
        self.cut_btn.setMenu(QMenu(self.cut_btn))
        v.addWidget(self.cut_btn)
        v.addWidget(self._button("Clear Clicks", "photoClicksOver", "Forget this outline's clicks and trace afresh", self.clicks_over))
        v.addWidget(section_head("Project Onto Terrain"))
        self.map_name = QLineEdit()
        self.map_name.setObjectName("photoMapName")
        self.map_name.setPlaceholderText("Map: the outline's name")
        self.map_name.setToolTip("The map of your own it is painted on; snow, plants and materials can then follow that map")
        self.soft = _spin("photoSoft", 0.0, 1000.0, 0.0, "How far its edge fades inwards", " m", 2, 0.5)
        self.soft.setPrefix("Soft edge ")
        self.close_gaps = _spin("photoGaps", 0.0, 1000.0, 3.0, "Gaps the photo can't see into (behind a bush, a dip) are filled up to this wide", " m", 1)
        self.close_gaps.setPrefix("Fill gaps under ")
        self.front = QCheckBox("Exclude Foreground")
        self.front.setToolTip("People and trees between the camera and the land, told by the depth")
        for w in (self.map_name, self.soft, self.close_gaps, self.front):
            v.addWidget(w)
        self.paint_btn = self._button("Project Onto Terrain", "photoPaint", "Paints this outline on the terrain, as the matched camera sees it", self.paint)
        v.addWidget(self.paint_btn)
        box_up(v)
        self.way = "click"
        return page

    @staticmethod
    def _faint(text: str) -> QLabel:
        w = QLabel(text)
        w.setObjectName("faint")
        return w

    # -- what is shown ------------------------------------------------------------------------------------------------------
    def node(self) -> dict | None:
        g = self.win.engine.scene.graph or {}
        n = g.get("nodes", {}).get(self.photo)
        return n if n is not None and n["type"] == NODE else None

    def data(self) -> dict:
        n = self.node()
        return data_of(n) if n is not None else {}

    def show_photo(self, node: str) -> None:
        if node != self.photo:
            self.photo, self.outline, self.pending_px, self.pending_at = node, "", None, None
        self.reload()

    def reload(self) -> None:
        """Show what the scene holds now (after any command, an undo, another scene)."""
        g = self.win.engine.scene.graph or {}
        there = [(k, Path(n["params"].get("picture", "")).name or k) for k, n in g.get("nodes", {}).items() if n["type"] == NODE]
        if self.photo not in dict(there):
            self.photo, self.outline, self.pending_px, self.pending_at = there[-1][0] if there else "", "", None, None
        self.picker.clear()
        for k, word in there:
            self.picker.addItem(word, k)
        self.picker.setCurrentIndex([k for k, _w in there].index(self.photo) if self.photo else -1)
        self.picker.setEnabled(bool(there))
        have = models.available()
        self.models_btn.setVisible(not have)
        data, node = self.data(), self.node()
        for w in (self.solve_btn, self.paint_btn, *self.tools.values(), self.view_btn, self.fit_btn, *self.ways.values()):
            w.setEnabled(node is not None)
        if node is None or not data:
            for s in (self.sheet, self.land):
                s.points, s.lines, s.rings, s.clicks, s.pending = [], [], [], [], None
                s.show_picture(None, (0, 0), "Open a photo to begin" if s is self.sheet else "The terrain shows here through the photo's camera")
            self._shown.clear()
            self.known.clear()
            self.outlines.clear()
            self.shore.clear()
            self.prompt.setText("Open a photo of a place, or drop one here from its folder.")
            return
        outs = data.get("outlines", [])
        if self.outline and self.outline not in [o["name"] for o in outs] and self.outline != self.outline_name.text().strip():
            self.outline = ""
        self._fill_lists(data, outs)
        self.front.setEnabled(have)
        rows = self.shows.model()
        if isinstance(rows, QStandardItemModel):
            rows.item(1).setEnabled(have)
        self._draw_marks(data, outs)
        self._pictures(node, data)
        self.length_row.setVisible(self.tool == "length")
        self.prompt.setText(self._ask(data))

    def _fill_lists(self, data: dict, outs: list) -> None:
        now = self.known.currentRow()
        self.known.clear()
        try:
            info = self.win.engine.photo_info(self.photo)
        except Exception as e:  # noqa: BLE001 - a camera that can't be matched is said, not a broken window
            info = {"points": [], "lines": []}
            self.said.setText(str(e))
        for i, p in enumerate(info["points"]):
            it = QListWidgetItem(f"{i + 1}.  {p['error']:.1f} px off")
            it.setData(Qt.ItemDataRole.UserRole, ("points", i))
            it.setToolTip("In the scene at " + ", ".join(f"{v:.2f}" for v in p["at"]))
            self.known.addItem(it)
        for i, p in enumerate(info["lines"]):
            it = QListWidgetItem(f"{p['axis'].upper()} line  {p['error']:.1f} px off")
            it.setData(Qt.ItemDataRole.UserRole, ("lines", i))
            self.known.addItem(it)
        if 0 <= now < self.known.count():
            self.known.setCurrentRow(now)
        self._show_weight()
        self.outlines.clear()
        for i, o in enumerate(outs):
            it = QListWidgetItem(o["name"])
            it.setData(Qt.ItemDataRole.UserRole, o["name"])
            it.setForeground(ink(RINGS[i % len(RINGS)]))
            self.outlines.addItem(it)
            if o["name"] == self.outline:
                self.outlines.setCurrentItem(it)
        self._fill_cuts([o["name"] for o in outs])
        was = self.shore.currentData()
        self.shore.clear()
        self.shore.addItem("Shoreline: None", "")
        for o in outs:
            self.shore.addItem(f"Shoreline: {o['name']}", o["name"])
        self.shore.setCurrentIndex(max(0, self.shore.findData(was)))

    def _fill_cuts(self, names: list[str]) -> None:
        self.cuts &= set(names)
        menu = self.cut_btn.menu()
        menu.clear()
        for n in names:
            if n != self.outline:
                act = menu.addAction(n)
                act.setCheckable(True)
                act.setChecked(n in self.cuts)
                act.toggled.connect(lambda on, n=n: self.leave_out(n, on))
        cut = [n for n in names if n in self.cuts and n != self.outline]
        self.cut_btn.setText("Leave Out: " + (", ".join(cut) or "None"))
        self.cut_btn.setEnabled(not menu.isEmpty())

    def leave_out(self, name: str, on: bool) -> None:
        self.cuts = self.cuts | {name} if on else self.cuts - {name}
        cut = sorted(self.cuts - {self.outline})
        self.cut_btn.setText("Leave Out: " + (", ".join(cut) or "None"))
        self.trace_again()

    def _draw_marks(self, data: dict, outs: list) -> None:
        trace = self.tabs.currentIndex() == 1
        self.sheet.points = [(*p["px"], str(i + 1)) for i, p in enumerate(data.get("points", ()))]
        self.sheet.points_move = not trace and self.tool in ("look", "point")
        self.sheet.lines = [(f"axis.{k['axis'][-1]}", tuple(k["from"]), tuple(k["to"])) for k in data.get("lines", ())]
        if data.get("length"):
            self.sheet.lines.append(("text.hi", tuple(data["length"]["from"]), tuple(data["length"]["to"])))
        if data.get("origin"):
            self.sheet.points.append((*data["origin"], "Origin"))
        paths = {}
        for o in outs:  # a big outline takes a moment to turn into a path: keep it while its rings are the same
            key = (len(o["rings"]), sum(map(len, o["rings"])), str(o["rings"][0][:3]), str(o.get("how")))
            old = self._paths.get(o["name"])
            paths[o["name"]] = old if old is not None and old[0] == key else (key, _path(o["rings"]))
        self._paths = paths
        self.sheet.rings = [(RINGS[i % len(RINGS)], paths[o["name"]][1], o["name"] == self.outline) for i, o in enumerate(outs)]
        now = next((o for o in outs if o["name"] == self.outline), None)
        if self.fresh is not None and self.fresh[0] == self.outline:
            self.sheet.clicks = list(self.fresh[1]) if trace else []
        else:
            self.sheet.clicks = list(now.get("how", {}).get("clicks", [])) if trace and now else []
        self.sheet.drags = "box" if trace and self.way == "box" else "line" if not trace and self.tool in ("x", "y", "z", "length") else ""
        self.sheet.pending = self.pending_px
        self.sheet.update()

    def _pictures(self, node: dict, data: dict) -> None:
        """Both pictures, made beside the app when what they show has changed."""
        e, size = self.win.engine, tuple(data["size"])
        nid, path, what = self.photo, node["params"].get("picture", ""), self.shows.currentData()

        def failed(kind: str, sheet: Sheet):
            def say(why: str) -> None:
                self._shown.pop(kind, None)
                sheet.show_picture(None, size, why)

            return say

        try:
            cam = e._photo_view(self.photo, data)
            land, key = e._photo_land()
        except Exception as err:  # noqa: BLE001 - said in the window
            self._shown.pop("land", None)  # so that it is drawn again once this is put right
            self.land.show_picture(None, size, str(err))
            return
        pose = (cam.eye.tobytes(), cam.turn.tobytes(), cam.focal, tuple(cam.shift), tuple(cam.bend), key)
        want = (path, what, pose if what == "both" else None)
        if self._shown.get("photo") != want:
            self._shown["photo"] = want
            if self.sheet._image is None:
                self.sheet.show_picture(None, size, "Reading the photo…")

            def photo():
                from ..photo import work

                if what == "depth":
                    d = work.nearness(path)
                    return np.repeat((255 * np.sqrt(d / max(float(d.max()), 1e-9))).astype(np.uint8)[:, :, None], 3, 2)
                rgb = work.picture(path)
                if what == "both":
                    from ..core.photo_commands import drawn

                    k = min(1.0, 2000 / max(size))
                    return drawn(rgb, k, *e._photo_folds(nid, data, k))
                return rgb

            self._beside("photo", photo, lambda rgb: self.sheet.show_picture(rgb, size), failed("photo", self.sheet))
        pts = data.get("points", ())
        if pts:
            px, z = cam.project([p["at"] for p in pts])
            self.land.points = [(float(x), float(y), str(i + 1)) for i, ((x, y), d) in enumerate(zip(px, z, strict=True)) if d > 0]
        else:
            self.land.points = []
        if self.pending_at is not None:
            px, z = cam.project([self.pending_at])
            self.land.pending = (float(px[0, 0]), float(px[0, 1])) if z[0] > 0 else None
        else:
            self.land.pending = None
        self.land.update()
        if self._shown.get("land") != pose:
            self._shown["land"] = pose
            k = SHOW / max(size)
            small = (max(8, round(size[0] * k)), max(8, round(size[1] * k)))

            def picture():
                from ..photo import land as L

                t = L.for_camera(land, cam, 0.5)
                return t, L.shaded(t, cam, land, small)

            def show(got):
                self._land = (got[0], cam)
                self.land.show_picture(got[1], size)

            self._beside("land", picture, show, failed("land", self.land))

    def _beside(self, kind: str, make, show, failed) -> None:
        """``make`` runs beside the app; ``show`` gets its answer, unless a newer one of its kind was asked for."""
        job, results = self.results.job(kind), self.results
        self.busy += 1

        def run():
            got, why = None, ""
            try:
                got = make()
            except Exception as e:  # noqa: BLE001 - any reason belongs in the window, not in a dead thread
                why = str(e) or type(e).__name__
            results.post(lambda: failed(why) if why else show(got), kind=kind, job=job)
            results.post(self._less)

        threading.Thread(target=run, name=f"photo-{kind}", daemon=True).start()

    def _less(self) -> None:
        self.busy -= 1

    def _follow(self, a: Sheet, b: Sheet) -> None:
        b.zoom, b.middle = a.zoom, a.middle
        b.update()

    def _ask(self, data: dict) -> str:
        if self.tabs.currentIndex() == 1:
            if not self.outline_name.text().strip():
                return "Name what you want to trace, then click it in the photo."
            return {"click": "Click it in the photo. Shift+click on what doesn't belong.", "box": "Drag a box round it in the photo.",
                    "colour": "Click places of that color; Shift+click on what only looks like it."}[self.way]
        if self.tool == "point":
            if self.pending_px is not None:
                return "Now click the same place on the land, or use Pick in Main View."
            if self.pending_at is not None:
                return "Now click the same place in the photo."
            n = len(data.get("points", ()))
            return "Click a place in the photo that you can find on the land too." if n < 4 else f"{n} points: press Solve Camera, or add more for a closer match."
        return next(tip for key, _w, tip in TOOLS if key == self.tool) + "."

    # -- the camera -----------------------------------------------------------------------------------------------------------
    def open_photo(self, path: str | None = None) -> None:
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, "Open Photo", "", PHOTOS)
        if path:
            self.said.setText("Reading the photo…")
            self.win.send("photo_match", picture=path)

    def pick_tool(self, key: str) -> None:
        self.tool, self.pending_px, self.pending_at = key, None, None
        for k, b in self.tools.items():
            b.setChecked(k == key)
        self._stop_picking()
        self.reload()

    def _send(self, command: str, **args) -> None:
        if self.node() is not None:
            self.win.send(command, photo=self.photo, **args)

    def _points(self) -> list:
        return [dict(p) for p in self.data().get("points", ())]

    def _pair(self) -> None:
        if self.pending_px is not None and self.pending_at is not None:
            new = {"px": [float(v) for v in self.pending_px], "at": [float(v) for v in self.pending_at]}
            self.pending_px = self.pending_at = None
            self._send("photo_known", points=[*self._points(), new])
        self.reload()

    def _photo_click(self, x: float, y: float, out: bool) -> None:
        if self.tabs.currentIndex() == 1:
            self._trace_click(x, y, not out)
        elif self.tool == "point":
            self.pending_px = (x, y)
            self._pair()
        elif self.tool == "origin":
            self._send("photo_known", zero=[x, y])

    def _land_click(self, x: float, y: float, _out: bool) -> None:
        if self.tabs.currentIndex() != 0 or self.tool != "point" or self._land is None:
            return
        from ..photo import land as L

        t, cam = self._land
        at = L.hit(t, cam.rays([[x, y]]))[0]
        if not np.isfinite(at).all():
            self.said.setText("That is the sky: click on the land.")
            return
        self.pending_at = at.tolist()
        self._pair()

    def pick_in_view(self) -> None:
        """The next click in the main window's view is the scene's side of a point."""
        self.pick_tool("point") if self.tool != "point" else None

        def spot(at, _thing):
            self._stop_picking()
            if at is None:
                self.said.setText("Nothing is there in the view: try again on an object or the ground.")
                return
            self.pending_at = [float(v) for v in at]
            self._pair()
            self.raise_()

        self.win.viewport.on_spot = self._spot = spot
        self.said.setText("Click the place in the main window's view.")

    def _stop_picking(self) -> None:
        if getattr(self, "_spot", None) is not None and self.win.viewport.on_spot is self._spot:
            self.win.viewport.on_spot = None
        self._spot = None

    def _point_moved(self, i: int, x: float, y: float) -> None:
        pts = self._points()
        if i < len(pts):
            pts[i]["px"] = [x, y]
            self._send("photo_known", points=pts)
        else:
            self._send("photo_known", zero=[x, y])

    def _point_removed(self, i: int) -> None:
        pts = self._points()
        if i < len(pts):
            self._send("photo_known", points=[p for j, p in enumerate(pts) if j != i])
        else:
            self._send("photo_known", zero=[])

    def _photo_drag(self, x0: float, y0: float, x1: float, y1: float) -> None:
        if self.tabs.currentIndex() == 1:
            if self.way == "box":
                w, h = self.sheet.size_px
                self._trace(clicks=[], box=[float(np.clip(x0, 0, w)), float(np.clip(y0, 0, h)), float(np.clip(x1, 0, w)), float(np.clip(y1, 0, h))])
        elif self.tool in ("x", "y", "z"):
            new = {"axis": self.tool, "from": [x0, y0], "to": [x1, y1]}
            self._send("photo_known", lines=[*self.data().get("lines", ()), new])
        elif self.tool == "length":
            self._send("photo_known", length={"axis": self.along.currentData(), "from": [x0, y0], "to": [x1, y1], "metres": self.metres.value()})

    def _picked_point(self) -> int:
        it = self.known.currentItem()
        what, i = it.data(Qt.ItemDataRole.UserRole) if it is not None else ("", -1)
        return i if what == "points" and i < len(self._points()) else -1

    def _show_weight(self) -> None:
        i = self._picked_point()
        self.weight.setEnabled(i >= 0)
        self.weight.blockSignals(True)
        self.weight.setValue(self._points()[i].get("weight", 1.0) if i >= 0 else 1.0)
        self.weight.blockSignals(False)

    def _weigh(self, value: float) -> None:
        i, pts = self._picked_point(), self._points()
        if i >= 0:
            pts[i]["weight"] = value
            self._send("photo_known", points=pts)

    def forget(self) -> None:
        it = self.known.currentItem()
        if it is not None:
            what, i = it.data(Qt.ItemDataRole.UserRole)
            self._send("photo_known", **{what: [p for j, p in enumerate(self.data().get(what, ())) if j != i]})

    def solve(self) -> None:
        names = {o["name"].lower(): o["name"] for o in self.data().get("outlines", ())}
        sky = names.get("sky", "") if self.skyline.isChecked() else ""
        args = {"refine": [k for k, c in self.refine.items() if c.isChecked()], "move": self.may_move.isChecked(), "skyline": self.skyline.isChecked(), "sky": sky,
                "shoreline": self.shore.currentData() or "", "near": self.near.value(), "any_direction": self.around.isChecked()}
        self._first("photo_solve", lambda e: e._photo_solve_job(self.photo, **args), "Finding the camera…", args)

    def _first(self, command: str, job, text: str, args: dict) -> None:
        """Work a command's slow part out beside the app, then send it."""
        if self.node() is None:
            return
        try:
            run = job(self.win.engine)
        except Exception as e:  # noqa: BLE001 - why it can't be done
            self.said.setText(str(e))
            return
        self.said.setText(text)
        photo = self.photo  # another may be picked meanwhile

        def send(_got) -> None:
            if photo in (self.win.engine.scene.graph or {}).get("nodes", {}):
                self.win.send(command, photo=photo, **args)

        self._beside("command", run, send, self.on_trouble)

    # -- tracing ---------------------------------------------------------------------------------------------------------------
    def pick_way(self, key: str) -> None:
        self.way = key
        self.reload_ways()
        self.reload()

    def reload_ways(self) -> None:
        for k, b in self.ways.items():
            b.setChecked(k == self.way)
        self.part.setVisible(self.way != "colour")
        self.reach.setVisible(self.way == "colour")

    def pick_outline(self, name: str) -> None:
        self.fresh = None
        self.outline = name
        self.outline_name.setText(name)
        how = next((o.get("how", {}) for o in self.data().get("outlines", ()) if o["name"] == name), {})
        self.cuts = set(how.get("without", ()))
        if how and not how.get("drawn"):
            self.way = "colour" if how.get("like") else "box" if how.get("box") else "click"
            for w, v in ((self.reach, how.get("reach", self.reach.value())), (self.smallest, int(how.get("smallest", 0)))):
                w.blockSignals(True)
                w.setValue(v)
                w.blockSignals(False)
            self.part.setCurrentIndex(max(0, self.part.findData(how.get("size", "auto"))))
        self.reload_ways()
        self.reload()

    def new_outline(self) -> None:
        self.fresh = None
        self.cuts = set()
        self.outline = ""
        self.outline_name.clear()
        self.outline_name.setFocus()
        self.outlines.setCurrentRow(-1)
        self.reload()

    def remove_outline(self) -> None:
        if self.outline in [o["name"] for o in self.data().get("outlines", ())]:
            self._send("photo_remove_outline", name=self.outline)
            self.new_outline()

    def clicks_over(self) -> None:
        self.fresh = (self.outline, [])
        self.sheet.clicks = []
        self.sheet.update()
        self.said.setText("Click again where it is.")

    def _trace_click(self, x: float, y: float, on: bool) -> None:
        if self.way == "box":
            return
        name = self.outline_name.text().strip()
        if not name:
            self.said.setText("Name the outline first.")
            self.outline_name.setFocus()
            return
        clicks = [*(self.sheet.clicks if name == self.outline else []), [x, y, on]]
        self.outline = name
        self.fresh = (name, clicks)
        self.sheet.clicks = clicks
        self.sheet.update()
        self._trace(clicks=clicks)

    def _trace(self, clicks: list, box: list | None = None) -> None:
        name = self.outline_name.text().strip()
        if not name:
            self.said.setText("Name the outline first.")
            return
        if box is None and not any(c[2] for c in clicks):
            return
        self.outline = name
        args = {"clicks": clicks, "box": box, "size": self.part.currentData(), "same_colour": self.way == "colour", "reach": self.reach.value(), "smallest": float(self.smallest.value()),
                "without": sorted(self.cuts - {name})}
        self._first("photo_outline", lambda e: e._photo_outline_job(self.photo, **args)[1], "Tracing…", {"name": name, **args})

    def trace_again(self) -> None:
        """The same clicks with the settings as they are now."""
        how = next((o.get("how", {}) for o in self.data().get("outlines", ()) if o["name"] == self.outline), {})
        if how.get("clicks") or how.get("box"):
            self._trace(how.get("clicks", []), how.get("box"))

    def paint(self) -> None:
        if self.outline not in [o["name"] for o in self.data().get("outlines", ())]:
            self.said.setText("Pick an outline first.")
            return
        args = {"close": self.close_gaps.value(), "leave_front": self.front.isChecked()}
        name = self.outline
        self._first("photo_paint", lambda e: e._photo_paint_job(self.photo, name, **args), "Laying it on the land…",
                    {"outline": name, "map": self.map_name.text().strip(), "soft": self.soft.value(), **args})

    # -- the engine's answers ----------------------------------------------------------------------------------------------------
    def on_done(self, name: str, result) -> None:
        """A command finished (the main window passes every one that can touch a photo)."""
        if name == "photo_match":
            self.photo = result["photo"]
            self.said.setText("Put the camera roughly where the photo was taken (Cameras panel, Move to View), then pair points or match the skyline.")
        elif name == "photo_solve":
            bits = [f"{result[k]:.1f} px off {word}" for k, word in (("skyline", "along the skyline"), ("shoreline", "along the shore")) if result.get(k) is not None]
            if result["each"] or result["lines"]:
                bits.insert(0, f"{result['error']:.1f} px off on points and lines")
            self.said.setText(f"Camera found: {', '.join(bits)}. It moved {result['moved']:.1f} m." + "".join(f" {n[0].upper()}{n[1:]}." for n in result["notes"]))
        elif name == "photo_outline":
            self.fresh = None
            sure = "" if result["score"] is None else f", {100 * result['score']:.0f} % sure"
            self.said.setText(f"{result['name']}: {result['rings']} outline{'' if result['rings'] == 1 else 's'}, {100 * result['share']:.1f} % of the photo{sure}.")
        elif name == "photo_paint":
            self.said.setText(f"{result['square_metres']:,.0f} m² painted on the map {result['map']}." + ("" if result["on_land"] > 0.98 else f" {100 * result['on_land']:.0f} % of the outline lies on land."))
        elif name in PHOTO_READS:
            return
        self.reload()

    def on_trouble(self, why: str) -> None:
        self.fresh = None  # a click that found nothing isn't kept
        self.said.setText(why)
        self.reload()

    def on_failed(self, _name: str, why: str) -> None:
        self.fresh = None
        self.said.setText(why)
        self.reload()

    def showEvent(self, e):
        super().showEvent(e)
        self.setAcceptDrops(True)
        self.reload_ways()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        files = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if files:
            self.open_photo(files[0])

    def closeEvent(self, e):
        self._stop_picking()
        super().closeEvent(e)
        self.win.setFocus()
