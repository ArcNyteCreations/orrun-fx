# SPDX-License-Identifier: GPL-3.0-or-later
"""The Render window: a finished picture to look at closely. Zoom and pan, exposure and gamma for looking, every layer of the
file and each channel, what is under the pointer, the last eight renders in slots, two of them compared (a wipe, side by side or
their difference) and a histogram. The words and keys are those of Blender's Image Editor.

The canvas works out only the pixels on screen, in tiles, so a 4K render with forty layers stays light. While a value is dragged it
draws at half size and sharpens when the hand rests."""

from __future__ import annotations

import math
import shutil
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..core.render_commands import RENDER_VIEWS
from ..render import layers as L
from .stage.paint import colour as qcolor
from .theme import TOKENS
from .ui_results import UiResults

SLOTS = 8
TILE = 256
MOST_TILES = 600
COMPARE = ("Off", "Wipe", "Side by Side", "Difference")
ZOOM_LOW, ZOOM_HIGH = 1.0 / 32.0, 64.0


class Canvas(QWidget):
    """The picture. ``show_pictures`` sets what is drawn; the rest is moving about in it."""

    looked = Signal(object)  # the pixel under the pointer (x, y), or None
    zoomed = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("renderCanvas")
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(320, 200)
        self.a: L.Rendered | None = None
        self.b: L.Rendered | None = None
        self.layer, self.channel, self.exposure, self.gamma, self.mode = L.COMBINED, "Color", 0.0, 1.0, "Off"
        self.view = ""  # the picture's own
        self.scale, self.origin = 1.0, QPointF(0.0, 0.0)  # screen pixels a picture pixel, where the picture's corner is
        self.fitted, self.split = True, 0.5
        self._levels: dict[tuple, list[np.ndarray]] = {}
        self._spans: dict[tuple, tuple | None] = {}
        self._tiles: OrderedDict[tuple, QImage] = OrderedDict()
        self._drag: tuple | None = None
        self._rough = False
        self._rest = QTimer(self)
        self._rest.setSingleShot(True)
        self._rest.setInterval(120)
        self._rest.timeout.connect(self._sharpen)

    # -- what is shown -------------------------------------------------------------------------------------------------
    def show_pictures(self, a: L.Rendered | None, b: L.Rendered | None, layer: str, mode: str) -> None:
        new_size = a is not None and (self.a is None or (a.width, a.height) != (self.a.width, self.a.height))
        self.a, self.b, self.layer, self.mode = a, b, layer, mode if b is not None else "Off"
        keep = {id(p) for p in (a, b) if p is not None}
        self._levels = {k: v for k, v in self._levels.items() if k[0] in keep and k[1] == layer}
        self._tiles.clear()
        if new_size or self.fitted:
            self.fit()
        self.update()

    def set_look(self, exposure: float, gamma: float, channel: str, settled: bool = True, view: str = "") -> None:
        if (exposure, gamma, channel, view) == (self.exposure, self.gamma, self.channel, self.view):
            return
        self.exposure, self.gamma, self.channel, self.view = exposure, gamma, channel, view
        self._rough = not settled
        if self._rough:
            self._rest.start()
        self._tiles.clear()
        self.update()

    def _sharpen(self) -> None:
        if self._rough:
            self._rough = False
            self.update()

    def _other_layer(self, pic: L.Rendered) -> str:
        return self.layer if self.layer in pic.names else L.COMBINED

    def pixels(self, pic: L.Rendered) -> np.ndarray:
        """The shown layer at full size."""
        return self._level(pic, 0)

    def _level(self, pic: L.Rendered, n: int) -> np.ndarray:
        name = self._other_layer(pic)
        k = (id(pic), name)
        if k not in self._levels:
            self._levels[k] = [pic.layer(name)]
            self._spans[k] = None if pic.is_light(name) else L.span_of(name, self._levels[k][0], pic.letters(name))
        ls = self._levels[k]
        while len(ls) <= n and min(ls[-1].shape[:2]) > 1:
            ls.append(L.halves(ls[-1]))
        return ls[min(n, len(ls) - 1)]

    def display(self, pic: L.Rendered, part: np.ndarray) -> np.ndarray:
        name = self._other_layer(pic)
        return L.shown(pic, name, part, self.channel, self.exposure, self.gamma, self._spans.get((id(pic), name)), self.view)

    def whole(self, most: int = 512) -> np.ndarray | None:
        """The shown picture as display values, at most about ``most`` pixels a side (the histogram)."""
        if self.a is None:
            return None
        n = max(0, math.ceil(math.log2(max(self.a.width, self.a.height) / most)))
        return self.display(self.a, self._level(self.a, n))

    def _tile(self, which: str, n: int, i: int, j: int) -> QImage | None:
        key = (which, n, i, j)
        if key in self._tiles:
            self._tiles.move_to_end(key)
            return self._tiles[key]
        a, b = self.a, self.b
        pic = b if which == "b" else a
        if pic is None:
            return None
        part = self._level(pic, n)[j * TILE:(j + 1) * TILE, i * TILE:(i + 1) * TILE]
        if not part.size:
            return None
        img = self.display(pic, part)
        if which == "d" and b is not None:
            h, w = part.shape[:2]
            full = self._level(b, n)
            y = np.minimum((np.arange(j * TILE, j * TILE + h) * b.height) // max(pic.height, 1), full.shape[0] - 1)
            x = np.minimum((np.arange(i * TILE, i * TILE + w) * b.width) // max(pic.width, 1), full.shape[1] - 1)
            img = L.difference(img, self.display(b, full[np.ix_(y, x)]))
        q = np.empty((*img.shape[:2], 4), np.uint8)
        q[..., :3] = np.clip(img * 255.0 + 0.5, 0, 255)
        q[..., 3] = 255
        out = QImage(q.tobytes(), q.shape[1], q.shape[0], 4 * q.shape[1], QImage.Format.Format_RGBX8888).copy()
        self._tiles[key] = out
        while len(self._tiles) > MOST_TILES:
            self._tiles.popitem(last=False)
        return out

    # -- drawing -------------------------------------------------------------------------------------------------------
    def _place(self, pic: L.Rendered, side: int = 0) -> QRectF:
        """Where a picture lies on screen: the second one is drawn as large as the first, beside it for side by side."""
        a = self.a or pic
        w, h = a.width * self.scale, a.height * self.scale
        return QRectF(self.origin.x() + side * (w + 8), self.origin.y(), w, h)

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), qcolor(str(TOKENS["bg.app"])))
        if self.a is None:
            p.setPen(qcolor(str(TOKENS["text.faint"])))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No render yet. Press F12 to make one")
            return
        at = self._place(self.a)
        if self.mode == "Wipe" and self.b is not None:
            x = at.x() + self.split * at.width()
            self._draw(p, "a", self.a, at, QRectF(at.x(), at.y(), x - at.x(), at.height()))
            self._draw(p, "b", self.b, at, QRectF(x, at.y(), at.right() - x, at.height()))
            p.setPen(QPen(qcolor(str(TOKENS["text.hi"])), 1))
            p.drawLine(QPointF(x, max(at.y(), 0.0)), QPointF(x, min(at.bottom(), float(self.height()))))
        elif self.mode == "Side by Side" and self.b is not None:
            self._draw(p, "a", self.a, at, at)
            other = self._place(self.b, 1)
            self._draw(p, "b", self.b, other, other)
        else:
            self._draw(p, "d" if self.mode == "Difference" else "a", self.a, at, at)

    def _draw(self, p: QPainter, which: str, pic: L.Rendered, at: QRectF, clip: QRectF) -> None:
        seen = clip.intersected(QRectF(self.rect()))
        if seen.isEmpty() or at.width() <= 0:
            return
        per = pic.width / at.width() / self.devicePixelRatioF()  # picture pixels a screen pixel
        n = max(0, math.floor(math.log2(per))) if per > 1.0 else 0
        if self._rough:
            n += 1
        lv = self._level(pic, n)
        n = min(n, len(self._levels[(id(pic), self._other_layer(pic))]) - 1)
        kx, ky = at.width() * (1 << n) / pic.width, at.height() * (1 << n) / pic.height  # screen a level pixel
        p.save()
        p.setClipRect(seen)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, per > 1.0 or self._rough)
        i0, i1 = (int(max((v - at.x()) / (kx * TILE), 0)) for v in (seen.left(), seen.right()))
        j0, j1 = (int(max((v - at.y()) / (ky * TILE), 0)) for v in (seen.top(), seen.bottom()))
        for j in range(j0, min(j1, (lv.shape[0] - 1) // TILE) + 1):
            for i in range(i0, min(i1, (lv.shape[1] - 1) // TILE) + 1):
                img = self._tile(which, n, i, j)
                if img is not None:
                    x0, y0 = at.x() + i * TILE * kx, at.y() + j * TILE * ky
                    p.drawImage(QRectF(x0, y0, img.width() * kx, img.height() * ky), img)
        p.restore()

    # -- moving about --------------------------------------------------------------------------------------------------
    def _across(self) -> float:
        """How wide everything shown is, in pictures."""
        return 2.0 if self.mode == "Side by Side" else 1.0

    def fit(self) -> None:
        """The whole picture, as large as the window allows (never larger than it is)."""
        self.fitted = True
        if self.a is None:
            return
        w, h = self.a.width * self._across(), self.a.height
        self.scale = max(min((self.width() - 16) / w, (self.height() - 16) / h, 1.0), ZOOM_LOW)
        self.origin = QPointF(0.5 * (self.width() - w * self.scale), 0.5 * (self.height() - h * self.scale))
        self.zoomed.emit(self.scale)
        self.update()

    def zoom_to(self, scale: float, at: QPointF | None = None) -> None:
        """``scale`` screen pixels a picture pixel, holding still what lies at ``at`` (the middle)."""
        at = at or QPointF(self.width() / 2, self.height() / 2)
        scale = min(max(scale, ZOOM_LOW), ZOOM_HIGH)
        k = scale / self.scale
        self.origin = QPointF(at.x() - (at.x() - self.origin.x()) * k, at.y() - (at.y() - self.origin.y()) * k)
        self.scale, self.fitted = scale, False
        self.zoomed.emit(scale)
        self.update()

    def pixel_at(self, pos: QPointF) -> tuple[int, int] | None:
        if self.a is None:
            return None
        x, y = (pos.x() - self.origin.x()) / self.scale, (pos.y() - self.origin.y()) / self.scale
        if self.mode == "Side by Side" and x * self.scale >= self.a.width * self.scale + 8:
            x -= self.a.width + 8 / self.scale
        i, j = math.floor(x), math.floor(y)
        return (i, j) if 0 <= i < self.a.width and 0 <= j < self.a.height else None

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        if self.fitted:
            self.fit()

    def wheelEvent(self, e) -> None:
        turn = e.angleDelta().y() or e.pixelDelta().y()
        if turn:
            self.zoom_to(self.scale * 2.0 ** (max(-480, min(480, turn)) / 480.0), e.position())
        e.accept()

    def mousePressEvent(self, e) -> None:
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        wipe = self.mode == "Wipe" and self.a is not None and e.button() == Qt.MouseButton.LeftButton \
            and abs(e.position().x() - self.origin.x() - self.split * self.a.width * self.scale) < 12
        self._drag = ("wipe",) if wipe else ("pan", e.position(), QPointF(self.origin))

    def mouseMoveEvent(self, e) -> None:
        d = self._drag
        if d is not None and self.a is not None:
            if d[0] == "wipe":
                self.split = min(max((e.position().x() - self.origin.x()) / max(self.a.width * self.scale, 1e-6), 0.0), 1.0)
            else:
                self.origin, self.fitted = d[2] + (e.position() - d[1]), False
            self.update()
        self.looked.emit(self.pixel_at(e.position()))

    def mouseReleaseEvent(self, _e) -> None:
        self._drag = None

    def leaveEvent(self, e) -> None:
        self.looked.emit(None)
        super().leaveEvent(e)

    def sizeHint(self) -> QSize:
        return QSize(960, 540)


class Histogram(QWidget):
    """How many pixels there are of each brightness, in red, green and blue."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(192, 64)
        self.counts: np.ndarray | None = None
        self.white = self.black = 0.0

    def take(self, img: np.ndarray | None) -> None:
        self.counts = None
        if img is not None:
            self.counts, self.white, self.black = L.histogram(img)
            self.setToolTip(f"Histogram of what is shown. {100 * self.white:.1f}% is plain white, {100 * self.black:.1f}% plain black")
        self.update()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), qcolor(str(TOKENS["bg.input"])))
        if self.counts is None:
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        inner = self.counts[:, 1:-1]
        top = max(float(np.sqrt(inner.max(initial=1))), 1.0)
        w, h, n = self.width(), self.height(), self.counts.shape[1]
        for row, key in zip(self.counts, ("dope.axis.x", "dope.axis.y", "dope.axis.z"), strict=True):
            path = QPainterPath(QPointF(0, h))
            for k, v in enumerate(np.minimum(np.sqrt(row) / top, 1.0)):
                path.lineTo(QPointF(w * k / (n - 1), h - v * (h - 4)))
            path.lineTo(QPointF(w, h))
            colour = qcolor(str(TOKENS[key]))
            colour.setAlphaF(0.7)
            p.fillPath(path, colour)


def _spin(value: float, low: float, high: float, step: float, tip: str) -> QDoubleSpinBox:
    from .main_window import ScrubSpinBox

    s = ScrubSpinBox()
    s.setDecimals(2)
    s.setRange(low, high)
    s.setSingleStep(step)
    s.setValue(value)
    s.setToolTip(tip)
    s.setFixedWidth(72)
    return s


class RenderView(QDialog):
    """The window round the canvas. One a main window: each render goes into the next slot (``add``)."""

    def __init__(self, parent=None, look=None):
        super().__init__(parent)
        self.look = look or dict  # how a file opened from disk is shown: the scene's view transform
        self.results = UiResults(self, "render-view")
        self._wants_size = False
        self.setObjectName("renderResult")
        self.setWindowTitle("Render")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowMaximizeButtonHint | Qt.WindowType.WindowMinimizeButtonHint)
        self.slots: list[dict | None] = [None] * SLOTS
        self.at, self.count = -1, 0
        self._dir = tempfile.TemporaryDirectory(prefix="orrunfx-renders-", ignore_cleanup_errors=True)
        self._busy = False
        self.canvas = Canvas(self)
        self.canvas.looked.connect(self._look_at)
        self.canvas.zoomed.connect(lambda s: self.zoom_label.setText(f"{100 * s:.0f}%"))
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)
        lay.addLayout(self._top())
        lay.addWidget(self.canvas, 1)
        lay.addLayout(self._bottom())
        self.info = QLabel("")
        self.info.setObjectName("faint")
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.info)
        self._sync()

    # -- the bars ------------------------------------------------------------------------------------------------------
    def _top(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(8)
        self.layer_box = QComboBox()
        self.layer_box.setToolTip("Which layer of the render is shown")
        self.layer_box.setMinimumContentsLength(16)
        self.layer_box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.layer_box.currentTextChanged.connect(lambda _t: self._show())
        self.channel_box = QComboBox()
        self.channel_box.addItems(L.CHANNELS)
        self.channel_box.setToolTip("Which channels are drawn")
        self.channel_box.currentTextChanged.connect(lambda _t: self._relook())
        self.view_box = QComboBox()
        self.view_box.addItem("As Rendered", "")
        for k in RENDER_VIEWS:
            self.view_box.addItem(k, k)
        self.view_box.setToolTip("How light becomes color on the screen (Blender's View Transform), for looking. The file is not changed")
        self.view_box.currentIndexChanged.connect(lambda _i: self._relook())
        self.exposure_box = _spin(0.0, -16.0, 16.0, 0.1, "Exposure for looking, in stops. The file is not changed")
        self.gamma_box = _spin(1.0, 0.1, 5.0, 0.05, "Gamma for looking. The file is not changed")
        self.exposure_box.valueChanged.connect(lambda _v: self._relook(False))
        self.gamma_box.valueChanged.connect(lambda _v: self._relook(False))
        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setToolTip("The picture as it was rendered: its view, exposure 0 and gamma 1")
        self.reset_btn.clicked.connect(self.reset_look)
        self.fit_btn = QPushButton("Fit")
        self.fit_btn.setToolTip("The whole picture in the window  (Home)")
        self.fit_btn.clicked.connect(self.canvas.fit)
        self.one_btn = QPushButton("1:1")
        self.one_btn.setToolTip("One screen pixel for each of the picture's  (Numpad 1)")
        self.one_btn.clicked.connect(self.full_size)
        self.zoom_label = QLabel("100%")
        self.zoom_label.setObjectName("faint")
        for text, w in (("Layer", self.layer_box), ("Channels", self.channel_box), ("View", self.view_box), ("Exposure", self.exposure_box), ("Gamma", self.gamma_box)):
            lab = QLabel(text)
            lab.setObjectName("faint")
            row.addWidget(lab)
            row.addWidget(w)
        row.addWidget(self.reset_btn)
        row.addStretch(1)
        for w in (self.zoom_label, self.fit_btn, self.one_btn):
            row.addWidget(w)
        return row

    def _bottom(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(8)
        self.slot_btns: list[QToolButton] = []
        for i in range(SLOTS):
            b = QToolButton()
            b.setText(str(i + 1))
            b.setCheckable(True)
            b.clicked.connect(lambda _c=False, i=i: self.use_slot(i))
            self.slot_btns.append(b)
        slots = QHBoxLayout()
        slots.setSpacing(0)
        for b in self.slot_btns:
            slots.addWidget(b)
        self.compare_box = QComboBox()
        self.compare_box.addItems(COMPARE)
        self.compare_box.setToolTip("Compare with another slot: drag the line for a wipe. Difference shows the change four times as strong")
        self.compare_box.currentTextChanged.connect(lambda _t: self._show())
        self.with_box = QComboBox()
        self.with_box.setToolTip("The slot to compare with")
        self.with_box.currentIndexChanged.connect(lambda _i: self._show())
        self.pixel_label = QLabel("")
        self.pixel_label.setTextFormat(Qt.TextFormat.PlainText)
        self.pixel_label.setMinimumWidth(1)
        self.histogram = Histogram(self)
        self.histogram_box = QCheckBox("Histogram")
        self.histogram_box.setChecked(True)
        self.histogram_box.toggled.connect(self._histogram_on)
        self.open_btn = QPushButton("Open…")
        self.open_btn.setToolTip("Look at an earlier render: an EXR with its layers, or a picture")
        self.open_btn.clicked.connect(lambda: self.open_file())
        self.save_btn = QPushButton("Save As…")
        self.save_btn.setToolTip("Save what is shown (this layer, with this exposure) as a picture, or the whole render as EXR")
        self.save_btn.clicked.connect(lambda: self.save_as())
        lab = QLabel("Slot")
        lab.setObjectName("faint")
        row.addWidget(lab)
        row.addLayout(slots)
        vs = QLabel("Compare")
        vs.setObjectName("faint")
        row.addWidget(vs)
        row.addWidget(self.compare_box)
        row.addWidget(self.with_box)
        row.addWidget(self.pixel_label, 1)
        row.addWidget(self.histogram)
        row.addWidget(self.histogram_box)
        row.addWidget(self.open_btn)
        row.addWidget(self.save_btn)
        return row

    # -- slots ---------------------------------------------------------------------------------------------------------
    def add(self, png: str, exr: str | None = None, look: dict | None = None, info: str = "", notes=()) -> None:
        """A finished render goes into the next slot and is shown. Its files are copied, so that the next render can take their
        place. A video that has no picture left is only named."""
        n, self.count = self.count, self.count + 1
        said = "\n".join([info, *notes]).strip()
        if self.current() is None:
            self.info.setText(said)

        def work() -> None:
            why = ""
            for src in (exr, png):  # the file with the layers, else the picture
                if not src:
                    continue
                kept = Path(self._dir.name) / f"{n:04d}{Path(src).suffix.lower()}"
                try:
                    shutil.copyfile(src, kept)
                    pic = L.Rendered(kept, look)
                    pic.layer(L.COMBINED if L.COMBINED in pic.names else pic.layers()[0])
                except (OSError, IndexError, L.LayerError) as e:
                    why = why or str(e)
                    kept.unlink(missing_ok=True)
                    continue
                slot = {"picture": pic, "name": Path(png).name, "info": info, "notes": list(notes), "file": kept}
                if not self.results.post(self._added, n % SLOTS, slot):
                    pic.close()
                return
            self.results.post(self.info.setText, f"{said}\nOpen the file to see it ({why})".strip())

        threading.Thread(target=work, name="render-view-open", daemon=True).start()

    def _added(self, i: int, slot: dict) -> None:
        self._drop(i)
        self.slots[i] = slot
        self.use_slot(i)
        if self._wants_size:
            self._wants_size = False
            self._size_to(slot["picture"])

    def open_file(self, path: str | None = None) -> None:
        """An earlier render from disk, into the next slot."""
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open Render", "", "Pictures (*.exr *.png *.jpg *.jpeg *.tif *.tiff *.webp *.bmp)")
        if path:
            self.add(path, path if path.lower().endswith(".exr") else None, self.look(), f"Opened {path}")

    def _drop(self, i: int) -> None:
        old, self.slots[i] = self.slots[i], None
        if old is not None:
            if self.canvas.a is old["picture"] or self.canvas.b is old["picture"]:
                self.canvas.show_pictures(None, None, L.COMBINED, "Off")
            old["picture"].close()
            Path(old["file"]).unlink(missing_ok=True)

    def use_slot(self, i: int) -> None:
        if self.slots[i] is not None:
            self.at = i
        self._sync()

    def step_slot(self, by: int) -> None:
        """The next slot that holds a render (J in Blender)."""
        full = [i for i, s in enumerate(self.slots) if s is not None]
        if full:
            self.use_slot(full[(full.index(self.at) + by) % len(full)] if self.at in full else full[-1])

    def current(self) -> dict | None:
        return self.slots[self.at] if self.at >= 0 else None

    def _sync(self) -> None:
        """The bars after another slot was chosen or filled."""
        self._busy = True
        try:
            cur = self.current()
            for i, b in enumerate(self.slot_btns):
                s = self.slots[i]
                b.setEnabled(s is not None)
                b.setChecked(i == self.at)
                b.setToolTip(f"{s['name']}. {s['info']}  ({i + 1})" if s else "Empty: each render fills the next slot")
            was, old = self.layer_box.currentText(), self.with_box.currentData()
            self.layer_box.clear()
            if cur is not None:
                self.layer_box.addItems(cur["picture"].layers())
                self.layer_box.setCurrentText(was if was in cur["picture"].names else L.COMBINED)
            self.with_box.clear()
            others = [i for i, s in enumerate(self.slots) if s is not None and i != self.at]
            for i in others:
                self.with_box.addItem(f"Slot {i + 1}", i)
            if others:
                before = max(others, key=lambda i: (self.at - i) % SLOTS == 1)
                self.with_box.setCurrentIndex(others.index(old if old in others else before))
            self.view_box.setEnabled(cur is None or not cur["picture"].finished)
            self.compare_box.setEnabled(bool(others))
            self.with_box.setEnabled(bool(others))
            self.info.setText("\n".join([cur["info"], *cur["notes"]]).strip() if cur else "")
            self.setWindowTitle(f"Render: {cur['name']}" if cur else "Render")
        finally:
            self._busy = False
        self._show()

    # -- showing -------------------------------------------------------------------------------------------------------
    def _show(self) -> None:
        if self._busy:
            return
        cur, i = self.current(), self.with_box.currentData()
        mode, layer = self.compare_box.currentText(), self.layer_box.currentText() or L.COMBINED
        other = self.slots[i] if mode != "Off" and i is not None else None
        job = self.results.job("show")
        if cur is None:
            self.canvas.show_pictures(None, None, L.COMBINED, "Off")
            self._count()
            return
        pics = [s["picture"] for s in (cur, other) if s is not None]
        for s in self.slots:
            if s is not None and s["picture"] not in (*pics, self.canvas.a, self.canvas.b):
                s["picture"].rest()
        need = [(p, layer if layer in p.names else L.COMBINED) for p in pics]
        if all(p.held(k) for p, k in need):
            self._put(pics, layer, mode)
            need = []
        if not need and all(pics[0].held(k) for k in pics[0].beside()):
            return

        def work() -> None:  # a layer of a large file takes a moment: the picture before stays until it is read
            try:
                for p, k in need:
                    p.layer(k)
                if need:
                    self.results.post(self._put, pics, layer, mode, kind="show", job=job)
                for k in pics[0].beside():
                    if self.results.current("show", job):
                        pics[0].layer(k)
            except L.LayerError as e:
                self.results.post(self.info.setText, str(e), kind="show", job=job)

        threading.Thread(target=work, name="render-view-layer", daemon=True).start()

    def _put(self, pics: list, layer: str, mode: str) -> None:
        side = (self.canvas.mode == "Side by Side") != (mode == "Side by Side" and len(pics) > 1)
        self.canvas.show_pictures(pics[0], pics[1] if len(pics) > 1 else None, layer, mode)
        if side:
            self.canvas.fit()
        self._count()

    def _relook(self, settled: bool = True) -> None:
        if not self._busy:
            self.canvas.set_look(self.exposure_box.value(), self.gamma_box.value(), self.channel_box.currentText(), settled,
                                 str(self.view_box.currentData() or ""))
            self._count()

    def reset_look(self) -> None:
        self.view_box.setCurrentIndex(0)
        self.exposure_box.setValue(0.0)
        self.gamma_box.setValue(1.0)

    def full_size(self) -> None:
        self.canvas.zoom_to(1.0 / self.canvas.devicePixelRatioF())

    def _histogram_on(self, on: bool) -> None:
        self.histogram.setVisible(on)
        self._count()

    def _count(self) -> None:
        if self.histogram_box.isChecked():
            self.histogram.take(self.canvas.whole(256))

    def _look_at(self, at) -> None:
        self.pixel_label.setText(self.pixel_text(at))

    def pixel_text(self, at: tuple[int, int] | None) -> str:
        """What the picture holds at a pixel: the file's numbers, the color on screen, what is there and how far."""
        cur = self.current()
        if at is None or cur is None:
            return ""
        pic, layer = cur["picture"], self.layer_box.currentText() or L.COMBINED
        if not pic.held(layer):
            return ""
        got = pic.pixel(layer, *at)
        if got is None:
            return ""
        x, y = at
        said = [f"X {x}  Y {pic.height - 1 - y}", "  ".join(f"{k} {v:.4g}" for k, v in got["values"].items())]
        c = np.clip(self.canvas.display(pic, pic.layer(layer)[y:y + 1, x:x + 1])[0, 0] * 255 + 0.5, 0, 255).astype(int)
        said.append("#{:02x}{:02x}{:02x}".format(*c))
        if "depth" in got:
            said.append(f"{got['depth']:.3f} m away")
        said += [got[k] for k in ("Object", "Material") if k in got]
        return "   ".join(said)

    # -- saving and keys -----------------------------------------------------------------------------------------------
    def save_as(self, path: str | None = None) -> str | None:
        cur = self.current()
        if cur is None:
            return None
        if path is None:
            kinds = "PNG image (*.png);;JPEG image (*.jpg);;TIFF image (*.tif)"
            if cur["file"].suffix == ".exr":
                kinds += ";;The whole render, all layers (*.exr)"
            path, _ = QFileDialog.getSaveFileName(self, "Save Render As", cur["name"], kinds)
        if not path:
            return None
        from ..render.picture import PictureError, write

        try:
            if Path(path).suffix.lower() == ".exr":
                if cur["file"].suffix != ".exr":
                    raise OSError("this render has no EXR file")
                shutil.copyfile(cur["file"], path)
            else:
                write(path, self.canvas.display(cur["picture"], self.canvas.pixels(cur["picture"])))
        except (OSError, PictureError, ValueError) as e:
            self.info.setText(f"Not saved: {e}")
            return None
        self.info.setText(f"Saved {path}")
        return path

    def keyPressEvent(self, e) -> None:
        k, mods = e.key(), e.modifiers()
        pad = bool(mods & Qt.KeyboardModifier.KeypadModifier)
        if pad and k == Qt.Key.Key_1:
            self.full_size()
        elif Qt.Key.Key_1 <= k <= Qt.Key.Key_8 and not pad:
            self.use_slot(k - Qt.Key.Key_1)
        elif k == Qt.Key.Key_J:
            self.step_slot(-1 if mods & Qt.KeyboardModifier.AltModifier else 1)
        elif k == Qt.Key.Key_Home:
            self.canvas.fit()
        elif k in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.canvas.zoom_to(self.canvas.scale * math.sqrt(2.0))
        elif k == Qt.Key.Key_Minus:
            self.canvas.zoom_to(self.canvas.scale / math.sqrt(2.0))
        else:
            super().keyPressEvent(e)

    def open_window(self) -> None:
        """Comes to the front; the first time, as large as the picture (within the screen)."""
        if not self.isVisible():
            cur = self.current()
            self._wants_size = cur is None
            if cur is not None:
                self._size_to(cur["picture"])
        self.show()
        self.raise_()
        self.activateWindow()

    def _size_to(self, pic: L.Rendered) -> None:
        screen = self.screen() or QGuiApplication.primaryScreen()
        room = screen.availableGeometry() if screen is not None else self.rect()
        self.resize(min(max(pic.width + 40, 1040), int(0.9 * room.width())), min(max(pic.height + 180, 520), int(0.9 * room.height())))

    def release(self) -> None:
        """Lets go of every picture (the main window is closing)."""
        self.results.close()
        for i in range(SLOTS):
            self._drop(i)
        self._dir.cleanup()


__all__ = ["COMPARE", "SLOTS", "Canvas", "Histogram", "RenderView"]
