# SPDX-License-Identifier: GPL-3.0-or-later
"""The one frame of every pop-up window (docs/UI_DESIGN.md, "Pop-up windows"): obsidian glass with a cut corner, a title row
that drags it, and buttons where the one that goes ahead is filled and one that can't be taken back is red. Return goes ahead,
Esc closes. ``tell``, ``confirm``, ``choose``, ``ask_name`` and ``ask_number`` are the small questions the app asks; file pickers
stay the system's own.
"""

from __future__ import annotations


from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QCursor, QFontMetrics, QPainter, QPolygon, QRegion
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QColorDialog,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..icons import icon
from ..theme import TOKENS
from .glass import chamfer_path, colour, glass_rim, obsidian_on, paint_obsidian_body

HEAD = 38  # px of the title row
EDGE = 7  # px at the border that resize the window
CUT = 10
Role = QDialogButtonBox.ButtonRole
Std = QDialogButtonBox.StandardButton
_AHEAD = (Role.AcceptRole, Role.YesRole, Role.ApplyRole)


def dress(box: QDialogButtonBox) -> None:
    """One filled button, the first that goes ahead; those that throw something away are red."""
    main = next((b for b in box.buttons() if b.property("role") == "danger" and b.property("default")), None)
    for b in box.buttons():
        role = box.buttonRole(b)
        if b.property("role") is None:
            if role == Role.DestructiveRole:
                b.setProperty("role", "danger")
            elif role in _AHEAD and main is None:
                b.setProperty("role", "main")
                main = b
        b.style().unpolish(b)  # the sheet colours by role
        b.style().polish(b)
        b.setMinimumWidth(max(88, b.sizeHint().width()))
        b.setCursor(Qt.CursorShape.PointingHandCursor)
    if main is not None and isinstance(main, QPushButton):
        main.setDefault(True)


class GlassDialog(QDialog):
    """A dialog in the app's own frame. Lay it out as any QDialog: the title row is outside its contents."""

    def __init__(self, parent: QWidget | None = None, art: str = "", framed: bool = True):
        super().__init__(parent)
        self.framed = framed
        self._grab: QPoint | None = None
        if not framed:
            return
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setMouseTracking(True)
        self.setContentsMargins(8, HEAD, 8, 8)
        self._art = QLabel(self)
        self._art.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        if art:
            self.set_art(art)
        self._title = QLabel(self)
        self._title.setObjectName("dialogTitle")
        self._title.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.close_btn = QToolButton(self)
        self.close_btn.setObjectName("dialogClose")
        self.close_btn.setAutoRaise(True)
        self.close_btn.setIcon(icon("x", "text.dim"))
        self.close_btn.setToolTip("Close  (Esc)")
        self.close_btn.setAccessibleName("Close")
        self.close_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.close_btn.clicked.connect(self.close)
        self.windowTitleChanged.connect(self._titled)

    def set_art(self, name: str) -> None:
        self._art.setPixmap(icon(name, "text").pixmap(QSize(16, 16)))
        self._place_head()

    def _titled(self, text: str) -> None:
        self._title.setText(text)
        self._place_head()

    def _place_head(self) -> None:
        if not self.framed or not hasattr(self, "close_btn"):
            return
        has = not self._art.pixmap().isNull()
        x = 16
        self._art.setVisible(has)
        if has:
            self._art.setGeometry(x, (HEAD - 16) // 2 + 1, 16, 16)
            x += 24
        self.close_btn.setGeometry(self.width() - 34, 7, 26, 26)
        room = max(0, self.width() - 40 - x)
        text = QFontMetrics(self._title.font()).elidedText(self.windowTitle(), Qt.TextElideMode.ElideRight, room)
        self._title.setText(text)
        self._title.setGeometry(x, 1, room, HEAD)

    # -- the frame ------------------------------------------------------------------------------------
    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        if self.framed:
            w, h, c = self.width(), self.height(), CUT
            self.setMask(QRegion(QPolygon([QPoint(c, 0), QPoint(w, 0), QPoint(w, h - c), QPoint(w - c, h), QPoint(0, h), QPoint(0, c)])))
            self._place_head()

    def paintEvent(self, e) -> None:
        if not self.framed:
            super().paintEvent(e)
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = chamfer_path(r, CUT)
        body = colour(str(TOKENS["glass.menu"]))
        body.setAlpha(255)  # nothing is behind a window of its own
        p.fillPath(path, body)
        if obsidian_on():
            paint_obsidian_body(p, path, r)
        p.fillRect(QRectF(4, 4, self.width() - 8, HEAD - 5), colour(str(TOKENS["band.head"])))
        glass_rim(p, r, CUT, self.isActiveWindow())
        p.end()

    def changeEvent(self, e) -> None:
        super().changeEvent(e)
        if e.type() == QEvent.Type.ActivationChange:
            self.update()

    def showEvent(self, e) -> None:
        if self.framed:
            for b in self.findChildren(QDialogButtonBox):
                dress(b)
            self._place_head()
            self._keep_on_screen()
        super().showEvent(e)

    def _keep_on_screen(self) -> None:
        """Never taller or wider than the screen it opens on: its buttons must be in reach."""
        s = self.screen() or QApplication.primaryScreen()
        if s is None:
            return
        room = s.availableGeometry().size() - QSize(24, 24)
        if self.width() > room.width() or self.height() > room.height():
            self.resize(min(self.width(), room.width()), min(self.height(), room.height()))

    # -- dragged by its title row, resized by its border -----------------------------------------------
    def _edges(self, at: QPointF) -> Qt.Edge:
        out = Qt.Edge(0)
        if self.minimumSize() == self.maximumSize():
            return out
        for near, edge in ((at.x() < EDGE, Qt.Edge.LeftEdge), (at.x() > self.width() - EDGE, Qt.Edge.RightEdge),
                           (at.y() < EDGE, Qt.Edge.TopEdge), (at.y() > self.height() - EDGE, Qt.Edge.BottomEdge)):  # fmt: skip
            if near:
                out |= edge
        return out

    def mousePressEvent(self, e) -> None:
        h = self.windowHandle()
        if self.framed and e.button() == Qt.MouseButton.LeftButton and h is not None:
            edges = self._edges(e.position())
            if edges and h.startSystemResize(edges):
                return
            if e.position().y() < HEAD:
                if not h.startSystemMove():
                    self._grab = e.globalPosition().toPoint() - self.pos()
                return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e) -> None:
        if self._grab is not None:
            self.move(e.globalPosition().toPoint() - self._grab)
            return
        if self.framed and not e.buttons():
            x, y = Qt.Edge.LeftEdge | Qt.Edge.RightEdge, Qt.Edge.TopEdge | Qt.Edge.BottomEdge
            on = self._edges(e.position())
            if on & x and on & y:
                same = bool(on & Qt.Edge.LeftEdge) == bool(on & Qt.Edge.TopEdge)
                self.setCursor(Qt.CursorShape.SizeFDiagCursor if same else Qt.CursorShape.SizeBDiagCursor)
            elif on:
                self.setCursor(Qt.CursorShape.SizeHorCursor if on & x else Qt.CursorShape.SizeVerCursor)
            else:
                self.unsetCursor()
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e) -> None:
        self._grab = None
        super().mouseReleaseEvent(e)


def words_label(text: str, rich: bool = False) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("dialogWords")
    lab.setWordWrap(True)
    lab.setTextFormat(Qt.TextFormat.RichText if rich else Qt.TextFormat.PlainText)
    if rich:
        lab.setOpenExternalLinks(True)
        lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
    return lab


class Message(GlassDialog):
    """A few words and the buttons: ``rows`` is (key, label, "main" | "danger" | "" | "cancel"). ``picked`` is the key pressed."""

    def __init__(self, parent, title: str, words: str, rows: list[tuple[str, str, str]], art: str = "info", rich: bool = False):
        super().__init__(parent, art)
        self.setObjectName("message")
        self.setWindowTitle(title)
        self.picked: str | None = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 8)
        lay.setSpacing(16)
        self.words = words_label(words, rich)
        self.words.setMinimumWidth(340)
        lay.addWidget(self.words, 1)
        self.box = QDialogButtonBox()
        self.keys: dict[str, QPushButton] = {}
        many = sum(kind == "main" for _k, _l, kind in rows)
        for key, label, kind in rows:
            role = {"cancel": Role.RejectRole, "danger": Role.DestructiveRole, "main": Role.AcceptRole}.get(kind, Role.ActionRole)
            b = self.keys[key] = self.box.addButton(label, role)
            b.setProperty("role", kind if kind in ("main", "danger") else "")
            if kind == "main" or kind == "danger" and not many:
                b.setDefault(True)
            b.clicked.connect(lambda _=False, k=key: self._press(k))
        lay.addWidget(self.box)

    def _press(self, key: str) -> None:
        self.picked = key
        self.done(QDialog.DialogCode.Accepted if self.box.buttonRole(self.keys[key]) != Role.RejectRole else QDialog.DialogCode.Rejected)


def choose(parent, title: str, words: str, rows: list[tuple[str, str, str]], art: str = "info", on_top: bool = False) -> str | None:
    """Ask, and wait: the key of the button pressed; None when it was closed or a "cancel" row was pressed."""
    d = Message(parent, title, words, rows, art)
    if on_top:  # it holds the window until answered: never behind another app
        d.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint)
    got = d.picked if d.exec() == QDialog.DialogCode.Accepted else None
    d.deleteLater()
    return got


def confirm(parent, title: str, words: str, go: str, danger: bool = False) -> bool:
    return choose(parent, title, words, [("go", go, "danger" if danger else "main"), ("no", "Cancel", "cancel")]) == "go"


def ask_save(parent, title: str, words: str) -> str:
    """Before something with unsaved work goes away: "save", "discard" or "cancel"."""
    rows = [("save", "Save", "main"), ("discard", "Don't Save", "danger"), ("cancel", "Cancel", "cancel")]
    return choose(parent, title, words, rows, "file_new") or "cancel"


def tell(parent, title: str, words: str, rich: bool = False, art: str = "info", wait: bool = False) -> Message:
    """Something to read. It does not stop the app unless ``wait``."""
    d = Message(parent, title, words, [("ok", "OK", "main")], art, rich)
    d.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, not wait)
    if wait:
        d.exec()
    else:
        d.open()
    return d


class NameBox(GlassDialog):
    """One line (or a few, ``tall``) of text. ``done_with`` gets it; an empty one can't go ahead unless ``empty``."""

    done_with = Signal(str)

    def __init__(self, parent, title: str, label: str, text: str = "", go: str = "OK", words: str = "", empty: bool = False,
                 tall: bool = False, art: str = "greasepencil"):
        super().__init__(parent, art)
        self.setObjectName("nameBox")
        self.setWindowTitle(title)
        self._empty = empty
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 8)
        lay.setSpacing(8)
        if words:
            lay.addWidget(words_label(words))
        if label:
            lab = QLabel(label)
            lab.setObjectName("fieldLabel")
            lay.addWidget(lab)
        self.edit: QLineEdit | QPlainTextEdit
        if tall:
            self.edit = QPlainTextEdit(text)
            self.edit.setTabChangesFocus(True)
            self.edit.setMinimumHeight(84)
        else:
            self.edit = QLineEdit(text)
            self.edit.selectAll()
        self.edit.setAccessibleName(label or title)
        self.edit.setMinimumWidth(340)
        lay.addWidget(self.edit)
        lay.addSpacing(8)
        lay.addStretch(1)
        self.box = QDialogButtonBox(Std.Ok | Std.Cancel)
        self.ok = self.box.button(Std.Ok)
        self.ok.setText(go)
        self.box.accepted.connect(self.accept)
        self.box.rejected.connect(self.reject)
        lay.addWidget(self.box)
        self.edit.textChanged.connect(self._ready)
        self.accepted.connect(lambda: self.done_with.emit(self.text()))
        self._ready()
        self.edit.setFocus()

    def text(self) -> str:
        return self.edit.text() if isinstance(self.edit, QLineEdit) else self.edit.toPlainText()

    def _ready(self, *_a) -> None:
        self.ok.setEnabled(self._empty or bool(self.text().strip()))


def ask_name(parent, title: str, label: str, text: str = "", go: str = "OK", words: str = "", empty: bool = False, tall: bool = False) -> str | None:
    """Ask for a name and wait: the text without spaces round it, None when it was given up."""
    d = NameBox(parent, title, label, text, go, words, empty, tall)
    got = d.text().strip() if d.exec() == QDialog.DialogCode.Accepted else None
    d.deleteLater()
    return got


class NumberBox(GlassDialog):
    def __init__(self, parent, title: str, label: str, value: float, lo: float, hi: float, decimals: int = 2, suffix: str = "", go: str = "Set",
                 words: str = "", step: float | None = None):
        super().__init__(parent, "options")
        self.setObjectName("numberBox")
        self.setWindowTitle(title)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 8)
        lay.setSpacing(8)
        if words:
            lay.addWidget(words_label(words))
        lab = QLabel(label)
        lab.setObjectName("fieldLabel")
        lay.addWidget(lab)
        self.edit = QDoubleSpinBox()
        self.edit.setDecimals(decimals)
        self.edit.setRange(lo, hi)
        self.edit.setSingleStep(step if step is not None else 10.0 ** -min(decimals, 1))
        self.edit.setSuffix(suffix)
        self.edit.setValue(value)
        self.edit.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.edit.setAccessibleName(label)
        self.edit.setMinimumWidth(260)
        lay.addWidget(self.edit)
        lay.addSpacing(8)
        lay.addStretch(1)
        self.box = QDialogButtonBox(Std.Ok | Std.Cancel)
        self.box.button(Std.Ok).setText(go)
        self.box.accepted.connect(self.accept)
        self.box.rejected.connect(self.reject)
        lay.addWidget(self.box)
        self.edit.setFocus()
        self.edit.selectAll()


def ask_number(parent, title: str, label: str, value: float, lo: float, hi: float, decimals: int = 2, suffix: str = "", go: str = "Set",
               words: str = "") -> float | None:
    d = NumberBox(parent, title, label, value, lo, hi, decimals, suffix, go, words)
    got = d.edit.value() if d.exec() == QDialog.DialogCode.Accepted else None
    d.deleteLater()
    return got


class ColourDialog(GlassDialog):
    """Qt's colour picker in the app's frame, with its numbers in sight (the arrows ate them) and nothing chosen yet."""

    currentColorChanged = Signal(QColor)
    colorSelected = Signal(QColor)

    def __init__(self, start: QColor | None, parent=None, title: str = "", words: str = "Select"):
        super().__init__(parent, "color")
        self.setObjectName("colourDialog")
        self.setWindowTitle(title or "Colour")
        self.inner = QColorDialog(self)
        self.inner.setWindowFlags(Qt.WindowType.Widget)
        self.inner.setOptions(QColorDialog.ColorDialogOption.NoButtons | QColorDialog.ColorDialogOption.DontUseNativeDialog)
        if start is not None:
            self.inner.setCurrentColor(start)
        for b in self.inner.findChildren(QAbstractSpinBox):
            b.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self._chosen = QColor()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 8)
        lay.addWidget(self.inner, 1)
        self.box = QDialogButtonBox(Std.Ok | Std.Cancel)
        self.box.button(Std.Ok).setText(words)
        self.box.accepted.connect(self.accept)
        self.box.rejected.connect(self.reject)
        lay.addWidget(self.box)
        self.inner.currentColorChanged.connect(self.currentColorChanged)
        self.inner.show()

    def currentColor(self) -> QColor:
        return self.inner.currentColor()

    def setCurrentColor(self, c: QColor) -> None:
        self.inner.setCurrentColor(c)

    def selectedColor(self) -> QColor:
        return self._chosen

    def accept(self) -> None:
        self._chosen = self.inner.currentColor()
        self.colorSelected.emit(self._chosen)
        super().accept()


def at_mouse(d: QWidget) -> None:
    """Put a small window by the mouse, inside its screen."""
    d.adjustSize()
    s = QApplication.screenAt(QCursor.pos()) or QApplication.primaryScreen()
    room, at = s.availableGeometry(), QCursor.pos()
    d.move(max(room.left(), min(at.x() - 40, room.right() - d.width())), max(room.top(), min(at.y() - 20, room.bottom() - d.height())))


__all__ = ["ColourDialog", "GlassDialog", "Message", "NameBox", "NumberBox", "ask_name", "ask_number", "ask_save", "at_mouse", "choose", "confirm", "dress", "tell"]
