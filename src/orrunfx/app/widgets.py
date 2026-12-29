# SPDX-License-Identifier: GPL-3.0-or-later
"""Building blocks for the Blender-style layout: area headers, property
panels and icon buttons."""

from __future__ import annotations

import re

from PySide6.QtCore import QEvent, QObject, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QCursor, QKeySequence, QPainter
from PySide6.QtWidgets import (
    QAbstractScrollArea,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayoutItem,
    QLineEdit,
    QPlainTextEdit,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStyle,
    QStyleOptionComboBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..core.params import choice_name
from .icons import icon, pixmap


class _WholeNumber(QObject):
    """A click into a number field picks the whole number, so what is typed replaces it, as in Blender. A second click puts
    the cursor between the digits, and clicks move it until the number is taken."""

    def __init__(self, box: QSpinBox | QDoubleSpinBox):
        super().__init__(box)
        self.box, self.edit = box, box.lineEdit()
        self.caret = self.picked = False
        self.edit.installEventFilter(self)
        box.editingFinished.connect(self._taken)

    def _taken(self) -> None:
        self.caret = self.picked = False
        self.edit.setModified(False)

    def eventFilter(self, obj, e) -> bool:  # noqa: N802 - Qt's name
        kind = e.type()
        if kind == QEvent.Type.MouseButtonPress and e.button() == Qt.MouseButton.LeftButton:
            self.caret = self.edit.hasFocus() and (self.caret or self.picked or self.edit.isModified())
        elif kind == QEvent.Type.MouseButtonRelease and e.button() == Qt.MouseButton.LeftButton and not self.caret and not self.edit.hasSelectedText():
            self.box.selectAll()
            self.picked = True
            return True
        elif kind == QEvent.Type.MouseButtonDblClick:
            self.box.selectAll()  # the number, not the digits on one side of its point
            return True
        elif kind == QEvent.Type.FocusOut:
            self.caret = self.picked = False
        return False


class WholeSpinBox(QSpinBox):
    """A field for a whole number (see _WholeNumber)."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        _WholeNumber(self)

    def keyPressEvent(self, e) -> None:
        """Return takes the number and gives the keys back to the view, as every number field does."""
        super().keyPressEvent(e)
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and isinstance(view := getattr(self.window(), "viewport", None), QWidget):
            view.setFocus(Qt.FocusReason.OtherFocusReason)


class RealSpinBox(QDoubleSpinBox):
    """A field for any number (see _WholeNumber)."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        _WholeNumber(self)


def section_head(text: str) -> QLabel:
    """The heading of a group of settings; ``box_up`` makes it the title of a box."""
    h = QLabel(text)
    h.setObjectName("sectionHead")
    return h


def box_up(lay: QVBoxLayout) -> None:
    """Put what stands under each heading (a label named sectionHead) of a page in a group box of its own."""
    items: list[tuple[int, QLayoutItem]] = []
    while lay.count():
        stretch = lay.stretch(0)  # before it is taken: then 0 is the next one
        if (taken := lay.takeAt(0)) is not None:
            items.append((stretch, taken))
    box: PropPanel | None = None
    for stretch, it in items:
        w, inner = it.widget(), it.layout()
        if isinstance(w, QLabel) and w.objectName() == "sectionHead":
            box = PropPanel(w.text())
            lay.addWidget(box)
            w.hide()
            w.deleteLater()
        elif isinstance(w, PropPanel) or it.spacerItem() is not None:  # a box already, or the stretch at the end
            box = None if w is not None else box
            lay.addItem(it)
        elif inner is not None:
            (box.body_layout if box is not None else lay).addLayout(inner)
        elif w is not None:
            (box.body_layout if box is not None else lay).addWidget(w, stretch)
            if box is not None and stretch:  # a list that takes the room left: so does its box
                lay.setStretchFactor(box, stretch)


def card(title: str, open_: bool = True) -> tuple[PropPanel, QFormLayout]:
    """A group box with a form in it."""
    p, form = PropPanel(title, open_), QFormLayout()
    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    p.body_layout.addLayout(form)
    return p, form


def page_of(*boxes: QWidget) -> QScrollArea:
    """Group boxes, one under another, as a page that scrolls."""
    holder = QWidget()
    v = QVBoxLayout(holder)
    v.setContentsMargins(0, 2, 0, 2)
    v.setSpacing(4)
    for b in boxes:
        v.addWidget(b)
    v.addStretch(1)
    page = QScrollArea()
    page.setWidgetResizable(True)
    page.setFrameShape(QFrame.Shape.NoFrame)
    page.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    page.setWidget(holder)
    return page


def icon_button(name: str, tip: str, slot=None, checkable: bool = False, object_name: str = "icon",
                size: int = 16, text: str = "") -> QToolButton:
    b = QToolButton()
    b.setObjectName(object_name)
    b.setIcon(icon(name, size=size))
    b.setIconSize(QSize(size, size))
    b.setToolTip(tip)
    b.setAccessibleName(tip.split("  (")[0])
    b.setCheckable(checkable)
    if text:
        b.setText(text)
        b.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
    if slot is not None:
        (b.toggled if checkable else b.clicked).connect(slot)
    b.setCursor(Qt.PointingHandCursor)
    return b


def join(buttons: list[QToolButton]) -> QWidget:
    """Lay buttons side by side with shared edges, like Blender's aligned rows."""
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(0)
    for i, b in enumerate(buttons):
        b.setObjectName("seg")
        b.setProperty("seg", "first" if i == 0 else "last" if i == len(buttons) - 1 else "mid")
        lay.addWidget(b)
    return w


class AreaHeader(QFrame):
    """The strip at the top of every area: editor icon and name, then its controls."""

    def __init__(self, icon_name: str, title: str):
        super().__init__()
        self.setObjectName("areaHeader")
        self.setFixedHeight(30)
        self.lay = QHBoxLayout(self)
        self.lay.setContentsMargins(8, 2, 6, 2)
        self.lay.setSpacing(4)
        self.mark = QLabel()  # which editor it is (the Stage's type picker says it there)
        self.mark.setPixmap(pixmap(icon_name, "text", 16))
        self.lay.addWidget(self.mark)
        self.title = QLabel(title)
        self.title.setObjectName("areaTitle")
        self.lay.addWidget(self.title)
        self.lay.addSpacing(8)

    def add(self, w: QWidget) -> QWidget:
        self.lay.addWidget(w)
        return w

    def stretch(self) -> None:
        self.lay.addStretch(1)


class Area(QFrame):
    """A rounded editor block: header on top, body below."""

    def __init__(self, icon_name: str, title: str, body: QWidget | None = None):
        super().__init__()
        self.setObjectName("area")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.header = AreaHeader(icon_name, title)
        lay.addWidget(self.header)
        self.body_layout = lay
        if body is not None:
            lay.addWidget(body, 1)


class ChoiceBox(QComboBox):
    """A pick from a list: it shows each choice in title case (core/params.py ``choice_name``) and hands back its key."""

    def __init__(self, options, now="", tip: str = "", setting: str = ""):
        super().__init__()
        for o in options:
            self.addItem(choice_name(str(o), setting), str(o))
        self.setToolTip(tip)
        self.put(now)

    def key(self) -> str:
        return str(self.currentData())

    def put(self, key) -> None:
        self.setCurrentIndex(self.findData(str(key)))


class PropPanel(QFrame):
    """One group of settings: a raised box with a soft shadow, its title with a disclosure triangle, then rows."""

    EDGE = 4  # px round the box for its shadow

    INSET = 10  # px the rows of a box inside another stand further in

    kept: dict[str, bool] = {}  # the boxes the user opened or closed: they stay so when a page is built again

    def __init__(self, title: str, open_: bool = True, inner: bool = False, keep: str = ""):
        """``inner``: a part of another group, in its box (Blender's subpanel): no box of its own. ``keep``: what it is remembered
        by when its title isn't enough."""
        super().__init__()
        self.keep = keep or title.split(" (")[0]
        open_ = self.kept.get(self.keep, open_)
        self.setObjectName("propPanel")
        self.inner = inner
        lay = QVBoxLayout(self)
        if inner:
            lay.setContentsMargins(0, 2, 0, 0)
        else:
            lay.setContentsMargins(self.EDGE + 6, self.EDGE + 3, self.EDGE + 8, self.EDGE + 8)
        lay.setSpacing(4)
        self.toggle = QToolButton()
        self.toggle.setObjectName("panelHeader")
        self.toggle.setText(title)
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle.setIconSize(QSize(10, 10))
        self.toggle.setCheckable(True)
        self.toggle.setChecked(open_)
        self.toggle.toggled.connect(self._set_open)
        self.toggle.clicked.connect(lambda on: self.kept.__setitem__(self.keep, bool(on)))
        self._head = QHBoxLayout()
        self._head.setContentsMargins(0, 0, 0, 0)
        self._head.addWidget(self.toggle, 1)
        lay.addLayout(self._head)
        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(self.INSET if inner else 4, 0, 0, 0)
        self.body_layout.setSpacing(3)
        lay.addWidget(self.body)
        self._set_open(open_)

    def add_to_header(self, w: QWidget) -> None:
        """A small button at the right end of the header."""
        self._head.addWidget(w)

    def _set_open(self, on: bool) -> None:
        self.toggle.setIcon(icon("disclosure_tri_down" if on else "disclosure_tri_right", size=10))
        self.body.setVisible(on)

    def paintEvent(self, _e) -> None:
        if self.inner:
            return
        from .stage.paint import paint_card

        p = QPainter(self)
        m = self.EDGE + 0.5
        paint_card(p, QRectF(self.rect()).adjusted(m, m - 1, -m, -m))
        p.end()

    @property
    def is_open(self) -> bool:
        return self.toggle.isChecked()


class EditorFocus(QObject):
    """Blender's rule: keys go to the editor under the mouse. Install on an editor widget with
    ``EditorFocus.install(widget, keys)``: hovering gives it keyboard focus (unless you are typing in a field
    or a popup is open), and ``keys`` (Qt key codes it handles itself, without Ctrl/Alt) win over window
    shortcuts while it has focus, so Home frames the node editor instead of resetting the simulation.
    The AI judge run (December 2026) found Tab, F and Home dead in the node editor until it was clicked."""

    def __init__(self, widget: QWidget, keys=()):
        super().__init__(widget)
        self.widget, self.keys = widget, set(keys)

    @classmethod
    def install(cls, widget: QWidget, keys=()) -> EditorFocus:
        f = cls(widget, keys)
        widget.installEventFilter(f)
        if isinstance(widget, QAbstractScrollArea):  # the mouse moves over its page
            widget.viewport().installEventFilter(f)
        widget.setAttribute(Qt.WA_Hover, True)
        return f

    def eventFilter(self, obj, e) -> bool:
        t = e.type()
        if t == QEvent.Enter and self._may_take_focus():
            self.widget.setFocus(Qt.MouseFocusReason)
        elif (t == QEvent.Type.MouseMove and not e.buttons() and not self.widget.hasFocus()  # back from a panel over it: no Enter then
              and (obj is not self.widget or self.widget.childAt(e.position().toPoint()) is None) and self._may_take_focus()):
            self.widget.setFocus(Qt.FocusReason.MouseFocusReason)
        elif (t == QEvent.ShortcutOverride and e.key() in self.keys
              and not e.modifiers() & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier)):
            e.accept()
            return True
        return False

    @staticmethod
    def takes(editor: QWidget, key) -> bool:
        """Whether ``editor`` has a use of its own for ``key``."""
        return any(isinstance(c, EditorFocus) and key in c.keys for c in editor.children())

    @staticmethod
    def under_mouse() -> QWidget | None:
        """The editor the mouse is right over, not over a panel or a button in it."""
        w = QApplication.widgetAt(QCursor.pos())
        if w is not None and isinstance(p := w.parentWidget(), QAbstractScrollArea) and p.viewport() is w:
            w = p  # the node graph is drawn on a page inside it
        return w if w is not None and any(isinstance(c, EditorFocus) for c in w.children()) else None

    def _may_take_focus(self) -> bool:
        from PySide6.QtWidgets import (
            QAbstractSpinBox,
            QApplication,
            QLineEdit,
            QPlainTextEdit,
            QTextEdit,
        )

        if QApplication.activePopupWidget() is not None or QApplication.activeModalWidget() is not None:
            return False
        if not self.widget.window().isActiveWindow():
            return False
        f = QApplication.focusWidget()
        if getattr(f, "keeps_focus", False):  # a pie over the view, until something is chosen
            return False
        return not isinstance(f, (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit))


def colour_dialog(colour, parent=None, title: str = ""):
    """The colour picker (stage/dialogs.py), nothing chosen yet."""
    from .stage.dialogs import ColourDialog

    return ColourDialog(colour, parent, title)


def pick_colour(colour, parent=None, title: str = ""):
    """Ask for a colour: an invalid one when it was given up."""
    from PySide6.QtGui import QColor

    d = colour_dialog(colour, parent, title)
    got = d.selectedColor() if d.exec() else QColor()
    d.deleteLater()
    return got


class PlaceholderCombo(QComboBox):
    """A combo box never narrower than its placeholder text (Qt sizes combos by their items only, so an empty
    one showing "No garment yet" was cut to "No garme" at 1366 wide)."""

    def _text_size(self, base: QSize) -> QSize:
        text = self.placeholderText()
        if not text:
            return base
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        fm = self.fontMetrics()
        need = self.style().sizeFromContents(QStyle.ContentsType.CT_ComboBox, opt,
                                             QSize(fm.horizontalAdvance(text), fm.height()), self)
        return QSize(max(base.width(), need.width()), base.height())

    def sizeHint(self) -> QSize:
        return self._text_size(super().sizeHint())

    def minimumSizeHint(self) -> QSize:
        return self._text_size(super().minimumSizeHint())


class ReflowBar(QFrame):
    """A slim tool bar of fields (combo boxes that stretch) and icon buttons: one row when the window is wide
    enough for every field at its natural width, else the buttons drop to a second row, so a field is never cut
    to a few letters (the 2D pattern bar at 1366 px showed "One s" and "canva"). When even the fields alone are
    wider than the bar at their smallest (a narrow Pattern card), the later fields wrap to a row of their own."""

    def __init__(self, fields: list, actions: list, stretch: tuple = ()):
        super().__init__()
        self.setObjectName("toolbar")
        self.fields, self.actions, self.stretch = list(fields), list(actions), set(stretch)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 4, 8, 4)
        outer.setSpacing(4)
        self.rows = []
        for _ in range(2):
            row = QHBoxLayout()
            row.setSpacing(4)
            self.rows.append(row)
        self.field_rows = [self.rows[0], QHBoxLayout()]  # the fields' own second row, used only when they wrap
        self.field_rows[1].setSpacing(4)
        for row in (self.rows[0], self.field_rows[1], self.rows[1]):
            outer.addLayout(row)
        self.two_rows = None
        self.split = None
        self._split(0)
        self._place(False)

    def needed(self) -> int:
        """The width one row needs with every field at its natural size."""
        sp = self.rows[0].spacing()
        ws = [min(w.sizeHint().width(), w.maximumWidth()) for w in self.fields + self.actions if not w.isHidden()]
        m = self.layout().contentsMargins()
        return sum(ws) + sp * max(0, len(ws) - 1) + m.left() + m.right()

    def _min_width(self, ws: list) -> int:
        lay = self.layout()
        assert lay is not None
        m = lay.contentsMargins()
        return sum(w.minimumSizeHint().width() for w in ws) + self.rows[0].spacing() * max(0, len(ws) - 1) \
            + m.left() + m.right()

    def _split(self, n: int) -> None:
        """Keep the first len(fields) - n fields on the first row and the last n on the second."""
        if n == self.split:
            return
        self.split = n
        for r in self.field_rows:
            while r.count():
                r.takeAt(0)  # the fields and the second row's stretch
        cut = len(self.fields) - n
        for i, f in enumerate(self.fields):
            self.field_rows[0 if i < cut else 1].addWidget(f, 1 if f in self.stretch else 0)
        if n:
            self.field_rows[1].addStretch(1)  # a wrapped field sits under the first, not centred

    def _place(self, two: bool) -> None:
        if two == self.two_rows:
            return
        self.two_rows = two
        for r in self.rows:
            for a in self.actions:
                r.removeWidget(a)
        while self.rows[1].count():  # the second row's stretch
            self.rows[1].takeAt(0)
        row = self.rows[1] if two else self.rows[0]
        for a in self.actions:
            row.addWidget(a)
        if two:
            self.rows[1].addStretch(1)

    def reflow(self) -> None:
        self._place(self.width() < self.needed())
        shown = [f for f in self.fields if not f.isHidden()]
        n = 0
        while n < len(shown) - 1 and self.width() < self._min_width(shown[: len(shown) - n]):
            n += 1
        self._split(n and len(self.fields) - self.fields.index(shown[len(shown) - n]))

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self.reflow()


def _unwritten(m) -> str:
    return "\n" if m[0] == "\\n" else m[0]


class LinesEdit(QPlainTextEdit):
    """A text of several lines, for settings that write a new line as \\n. ``done`` gives the setting's text once the field is
    left, or with Ctrl+Enter."""

    done = Signal(str)

    def __init__(self, text: str, max_len: int, parent=None):
        super().__init__(parent)
        self.setObjectName("lines")
        self.max_len = max_len
        self.put(text)
        self.setTabChangesFocus(True)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        rows = min(max(self.toPlainText().count("\n") + 1, 1), 8)
        self.setFixedHeight(rows * self.fontMetrics().lineSpacing() + 12)

    def put(self, text: str) -> None:
        """Show the setting's text; ``done`` says nothing of it."""
        self.setPlainText(re.sub(r"\\\\|\\n", _unwritten, text))
        self._last = self.value()

    def value(self) -> str:
        return self.toPlainText().replace("\n", "\\n")[: self.max_len]

    def commit(self) -> None:
        if self.value() != self._last:
            self._last = self.value()
            self.done.emit(self._last)

    def focusOutEvent(self, e) -> None:
        super().focusOutEvent(e)
        if e.reason() != Qt.FocusReason.PopupFocusReason:
            self.commit()

    def keyPressEvent(self, e) -> None:
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.commit()
            return
        super().keyPressEvent(e)


class SceneUndo(QObject):
    """Ctrl+Z in a field takes back what is half typed there; with nothing half typed it is the scene's, as is Redo. A field
    swallowed it whatever it held, so an undo pressed right after typing a setting was lost (bots, 2026-12-28)."""

    def eventFilter(self, obj, e) -> bool:
        kind = e.type()
        if kind not in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress):
            return False
        edit = obj if isinstance(obj, QLineEdit) else obj.lineEdit() if isinstance(obj, QAbstractSpinBox) else None
        if edit is None:
            return False
        if kind == QEvent.Type.KeyPress:
            if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):  # taken: it is no longer half typed
                QTimer.singleShot(0, edit, lambda: edit.setModified(False))
            return False
        box = obj.parent() if isinstance(obj, QLineEdit) else obj
        if edit.isModified() or getattr(box, "half_typed", False) or not (e.matches(QKeySequence.StandardKey.Undo) or e.matches(QKeySequence.StandardKey.Redo)):
            return False
        e.ignore()  # the window's shortcut gets it
        return True


class WheelScrolls(QObject):
    """The wheel over a number, a list or a slider in a scrolling panel scrolls the panel and never changes the value
    (Ctrl+wheel does), as in Blender: a scroll down the sidebar must not edit what passes under the mouse."""

    def eventFilter(self, obj, e) -> bool:
        if e.type() == QEvent.Type.Polish and isinstance(obj, (QAbstractSpinBox, QComboBox, QSlider)) and obj.focusPolicy() == Qt.FocusPolicy.WheelFocus:
            obj.setFocusPolicy(Qt.FocusPolicy.StrongFocus)  # nor does it take the keys: Tab over the node editor went to the field scrolled past
        if e.type() != QEvent.Type.Wheel or e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            return False
        field = obj.parent() if isinstance(obj, QLineEdit) else obj
        if not isinstance(field, (QAbstractSpinBox, QComboBox, QSlider)):
            return False
        area = field.parentWidget()
        while area is not None and not isinstance(area, QAbstractScrollArea):
            area = area.parentWidget()
        if area is None:
            return False
        bar = area.verticalScrollBar()
        if bar.maximum() > bar.minimum():
            QApplication.sendEvent(bar, e)
        return True
