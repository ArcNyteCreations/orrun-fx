# SPDX-License-Identifier: GPL-3.0-or-later
"""One-click wedging: try a parameter at several values and see them side by side (Houdini's wedge, made quick).

Right-click any number field > Wedge…: pick the range and how many tries. Each value is set, the shot is
cooked to the chosen frame, and the viewport is captured; then the original value comes back and a contact
sheet (one picture per value, labelled) is saved and shown. Nothing about the scene changes in the end.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
)

from .theme import TOKENS
from .stage import dialogs as DLG
from .widgets import RealSpinBox, WholeSpinBox

TILE_W = 480


def values_between(lo: float, hi: float, count: int, integer: bool = False) -> list[float]:
    """count evenly spaced values from lo to hi (rounded and de-duplicated for whole-number params)."""
    count = max(2, int(count))
    vals = [float(v) for v in np.linspace(lo, hi, count)]
    if integer:
        vals = list(dict.fromkeys(round(v) for v in vals))
    return vals


@dataclass
class WedgePlan:
    owner: str  # object name, or a node owner key
    key: str
    axis: str | None
    label: str  # shown on the sheet, e.g. "heavy.mass"
    original: float
    values: list[float]
    frame: int
    folder: Path
    shots: list[tuple[float, QImage]] = field(default_factory=list)


class WedgeDialog(DLG.StageDialog):
    """Range, number of tries and the frame to look at."""

    def __init__(self, parent, label: str, value: float, frame: int, max_frame: int, integer: bool = False):
        super().__init__(parent)
        self.setWindowTitle(f"Wedge {label}")
        lay = QVBoxLayout(self)
        intro = QLabel(f"Cook the shot once per value of <b>{label}</b> and compare them on one sheet. "
                       "The value you have now comes back afterwards.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        form = QFormLayout()
        span = abs(value) * 0.5 or 1.0
        self.lo, self.hi = RealSpinBox(), RealSpinBox()
        for box, v in ((self.lo, value - span), (self.hi, value + span)):
            box.setRange(-1e9, 1e9)
            box.setDecimals(0 if integer else 3)
            box.setValue(v)
        self.count = WholeSpinBox()
        self.count.setRange(2, 16)
        self.count.setValue(4)
        self.frame = WholeSpinBox()
        self.frame.setRange(1, max(1, max_frame))
        self.frame.setValue(max(1, min(frame or 24, max_frame)))
        form.addRow("From", self.lo)
        form.addRow("To", self.hi)
        form.addRow("Variations", self.count)
        form.addRow("Preview Frame", self.frame)
        lay.addLayout(form)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Wedge")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.integer = integer

    def values(self) -> list[float]:
        return values_between(self.lo.value(), self.hi.value(), self.count.value(), self.integer)


class WedgeRun(QObject):
    """Drives the window: set a value, wait for the build, cook to the frame, capture; repeat, then restore."""

    progress = Signal(int, int)  # done, total
    finished = Signal(str)  # contact sheet path ("" when cancelled)

    def __init__(self, window, plan: WedgePlan, timeout: float = 600.0):
        super().__init__(window)
        self.w, self.plan = window, plan
        self.i = 0
        self.state = "set"
        self.deadline = 0.0
        self.timeout = timeout
        self.cancelled = False
        self.timer = QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self._tick)

    def start(self) -> None:
        self.w.notice(f"Wedging {self.plan.label}: {len(self.plan.values)} tries (Esc stops)", 0)
        self.timer.start()

    def cancel(self) -> None:
        self.cancelled = True

    def _tick(self) -> None:
        w, p = self.w, self.plan
        if self.cancelled or (self.deadline and time.time() > self.deadline):
            self._finish()
            return
        if self.state == "set":
            w._edit(p.owner, p.key, p.axis, p.values[self.i])
            self.deadline = time.time() + self.timeout
            self.state = "built"
        elif self.state == "built" and not w.busy:
            w.cook_to(p.frame)
            self.state = "cooked"
        elif self.state == "cooked" and not w.busy and p.frame in w.frames:
            w._show(w.frames[p.frame])
            w.slider.blockSignals(True)
            w.slider.setValue(p.frame)
            w.slider.blockSignals(False)
            self.state = "capture"
        elif self.state == "capture":  # one tick later, so the viewport has drawn the frame
            shot = w.view_thumbnail(whole=True)  # a QImage from the GL viewport, a QPixmap from the software one
            p.shots.append((p.values[self.i], shot.toImage() if isinstance(shot, QPixmap) else shot))
            self.i += 1
            self.progress.emit(self.i, len(p.values))
            if self.i >= len(p.values):
                self._finish()
            else:
                self.state = "set"

    def _finish(self) -> None:
        self.timer.stop()
        p = self.plan
        self.w._edit(p.owner, p.key, p.axis, p.original)  # the scene ends as it began
        path = ""
        try:
            if p.shots and not self.cancelled:
                path = str(save_sheet(p))
        finally:  # whatever happens, the window hears that the wedge ended
            self.finished.emit(path)


def contact_sheet(label: str, shots: list[tuple[float, QImage]], cols: int | None = None) -> QImage:
    """Shots in a grid, each labelled ``label = value`` underneath."""
    n = len(shots)
    cols = cols or min(4, n)
    rows = (n + cols - 1) // cols
    first = shots[0][1]
    th = round(TILE_W * first.height() / max(1, first.width()))
    cap, pad = 28, 10
    sheet = QImage(pad + cols * (TILE_W + pad), pad + rows * (th + cap + pad), QImage.Format_RGB32)
    sheet.fill(QColor(TOKENS["bg.app"]))
    qp = QPainter(sheet)
    qp.setRenderHint(QPainter.SmoothPixmapTransform)
    f = QFont(qp.font())
    f.setPixelSize(15)
    qp.setFont(f)
    for k, (value, img) in enumerate(shots):
        x = pad + (k % cols) * (TILE_W + pad)
        y = pad + (k // cols) * (th + cap + pad)
        qp.drawImage(QRectF(x, y, TILE_W, th), img)
        qp.setPen(QColor(TOKENS["text"]))
        text = f"{label} = {value:g}"
        qp.drawText(QRectF(x, y + th, TILE_W, cap), Qt.AlignCenter, text)
    qp.end()
    return sheet


def save_sheet(plan: WedgePlan) -> Path:
    plan.folder.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in plan.label)
    path = plan.folder / f"wedge_{safe}_{time.strftime('%Y%m%d-%H%M%S')}.png"
    contact_sheet(plan.label, plan.shots).save(str(path))
    return path


class SheetViewer(DLG.StageDialog):
    def __init__(self, parent, path: str):
        super().__init__(parent)
        self.setWindowTitle(f"Wedge: {Path(path).name}")
        lay = QVBoxLayout(self)
        note = QLabel(f"Saved to {path}")
        note.setObjectName("faint")
        note.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(note)
        pic = QLabel()
        pic.setPixmap(QPixmap(path))
        area = QScrollArea()
        area.setWidget(pic)
        lay.addWidget(area, 1)
        self.resize(min(1400, pic.pixmap().width() + 40), min(900, pic.pixmap().height() + 80))
