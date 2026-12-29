# SPDX-License-Identifier: GPL-3.0-or-later
"""The rows of the Tool page (Edit, Parts, Sculpt, Paint, Rig): boxes as on every other page, a setting's name on the left and its
slider, list or buttons on the right, as in Blender's Tool tab (grouping judge, 2026-12-29)."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from PySide6.QtCore import QSignalBlocker, Qt, QTimer
from PySide6.QtWidgets import QComboBox, QGridLayout, QHBoxLayout, QLabel, QSizePolicy, QWidget

from .stage.components import StageButton, ui_font
from .theme import TOKENS
from .widgets import PropPanel

NAMES = 104  # px of the names' column
ROW = 26  # px of a row, as on every other page


class Rows(QGridLayout):
    """Settings under each other: ``add(name, field)``; ``show(field, on)`` shows or hides a whole row."""

    def __init__(self) -> None:
        super().__init__()
        self.setContentsMargins(0, 0, 0, 0)
        self.setHorizontalSpacing(int(TOKENS["space.2"]))
        self.setVerticalSpacing(4)
        self.setColumnMinimumWidth(0, NAMES)
        self.setColumnStretch(1, 1)
        self.names: dict[QWidget, QLabel] = {}
        self._next = 0

    def add(self, name: str, field: QWidget, tip: str = "") -> QLabel:
        lb = QLabel(name)
        lb.setObjectName("editBoxLabel")
        lb.setFont(ui_font("size.xs"))
        lb.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        lb.setToolTip(tip or field.toolTip())
        field.setMinimumHeight(ROW)
        if field.sizePolicy().verticalPolicy() == QSizePolicy.Policy.Preferred:
            field.setMaximumHeight(ROW)
        self.addWidget(lb, self._next, 0)
        self.addWidget(field, self._next, 1)
        self.names[field] = lb
        self._next += 1
        return lb

    def show(self, field: QWidget, on: bool) -> None:
        field.setVisible(on)
        self.names[field].setVisible(on)


class Choice(QComboBox):
    """A list of choices; ``picked(key)`` is called when the user takes one."""

    def __init__(self, name: str, choices: Iterable[tuple], picked: Callable, tip: str = ""):
        super().__init__()
        for key, word in choices:
            self.addItem(word, key)
        self.setAccessibleName(name)
        self.setToolTip(tip or name)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumContentsLength(6)
        self.activated.connect(lambda _i: picked(self.currentData()))

    def put(self, key) -> None:
        with QSignalBlocker(self):
            self.setCurrentIndex(self.findData(key))


def box(title: str, keep: str, page: QWidget, open_: bool = True) -> PropPanel:
    """A box of the page, remembered open or closed under ``keep``; the page is measured again when it opens or closes."""
    b = PropPanel(title, open_=open_, keep=keep)
    fit = getattr(page, "_fit", None) or page.adjustSize
    b.toggle.toggled.connect(lambda _on: QTimer.singleShot(0, page, fit))
    return b


def rows_in(panel: PropPanel) -> Rows:
    r = Rows()
    panel.body_layout.addLayout(r)
    return r


def side_by_side(*buttons: QWidget) -> QWidget:
    """Buttons that share a row, each as wide as the others."""
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(2)
    for b in buttons:
        b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        lay.addWidget(b, 1)
    return w


def axes(prefix: str, tip: str, picked: Callable[[str], None]) -> tuple[QWidget, dict[str, StageButton]]:
    """X, Y and Z to switch on and off."""
    made = {}
    for a in "xyz":
        b = made[a] = StageButton(a.upper(), tip.format(a.upper()) + ("  (X)" if a == "x" else ""), checkable=True)
        b.setObjectName(f"{prefix}_{a}")
        b.clicked.connect(lambda _=False, a=a: picked(a))
    return side_by_side(*made.values()), made


__all__ = ["Choice", "Rows", "axes", "box", "rows_in", "side_by_side"]
