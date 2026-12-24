# SPDX-License-Identifier: GPL-3.0-or-later
"""A tray of settings from a table: the render settings past the first page (core/render_options.py) and the view settings of a
camera (core/view_options.py). Rows, the white bar on a changed value and the right-click menu are the Lens's own
(lens_trays.PropRow), a tab for each group, and a filter that looks through all of them."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea, QSizePolicy, QStackedWidget, QVBoxLayout, QWidget

from ..scene.object_props import PropDef
from .lens_trays import PropRow


def prop_of(key: str, option) -> PropDef:
    s = option.spec
    kind = "text" if s.text else "bool" if s.toggle else "enum" if s.choices else "int" if s.integer else "float"
    label = f"{s.label} ({s.unit})" if s.unit else s.label
    return PropDef(key, label, option.group, option.group, kind, option.default, option.blender, help=s.help, lo=s.min, hi=s.max,
                   options=tuple(s.choices), decimals=s.decimals, step=s.step, most=s.max_len)


class OptionForm(QWidget):
    """``options``: {key: Option}. ``on_set(key, value)`` runs on every change; :meth:`values` holds them all."""

    def __init__(self, options: dict, values: dict, on_set: Callable[[str, object], None] | None = None, name: str = "optionForm"):
        super().__init__()
        self.setObjectName(name)
        self.options, self.on_set = options, on_set
        self.defaults = {k: o.default for k, o in options.items()}
        self._values = {**self.defaults, **{k: v for k, v in values.items() if k in options}}
        self.rows: dict[str, PropRow] = {}
        self.lays: dict[str, QVBoxLayout] = {}
        self.tabs: dict[str, QPushButton] = {}
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.filter = QLineEdit()
        self.filter.setObjectName(f"{name}Filter")
        self.filter.setPlaceholderText("Filter settings")
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(self._filtered)
        lay.addWidget(self.filter)
        bar = QGridLayout()
        bar.setSpacing(2)
        lay.addLayout(bar)
        self.pages = QStackedWidget()
        self.pages.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        lay.addWidget(self.pages, 1)
        self.groups = tuple(dict.fromkeys(o.group for o in options.values()))
        for i, g in enumerate(self.groups):
            page = QWidget()
            pl = QVBoxLayout(page)
            pl.setContentsMargins(0, 4, 0, 0)
            pl.setSpacing(4)
            self.lays[g] = pl
            area = QScrollArea()  # a long group scrolls in a short panel
            area.setWidgetResizable(True)
            area.setFrameShape(QScrollArea.Shape.NoFrame)
            area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            area.setWidget(page)
            self.pages.addWidget(area)
            b = QPushButton(g)
            b.setObjectName("optionTab")
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, g=g: self.show_group(g))
            across = 3 if max(map(len, self.groups)) > 10 else 4
            bar.addWidget(b, i // across, i % across)
            self.tabs[g] = b
        self.label_width = {g: max(QLabel(prop_of(k, o).label).sizeHint().width() for k, o in options.items() if o.group == g) + 4 for g in self.groups}
        for k in options:
            self._row(k)
        for pl in self.lays.values():
            pl.addStretch(1)
        foot = QHBoxLayout()
        self.count = QLabel()
        self.count.setObjectName("faint")
        foot.addStretch(1)
        foot.addWidget(self.count)
        lay.addLayout(foot)
        self._counted()
        if self.groups:
            self.show_group(self.groups[0])

    def _row(self, key: str) -> None:
        o = self.options[key]
        v = self._values[key]
        row = PropRow(prop_of(key, o), v, v != o.default, "render", self._set)
        row.setToolTip(o.spec.help or o.spec.label + (f"\nBlender: {o.blender}" if o.blender else ""))
        row.label.setMinimumWidth(self.label_width[o.group])  # the fields of a tab line up
        lay = self.lays[o.group]
        old = self.rows.get(key)
        if old is None:
            lay.addWidget(row)
        else:
            i = lay.indexOf(old)
            lay.takeAt(i)
            row.setVisible(not old.isHidden())
            lay.insertWidget(i, row)
            old.hide()
            old.deleteLater()
        self.rows[key] = row

    def _set(self, key: str, value) -> None:
        o = self.options[key]
        reset = value is None
        value = o.default if reset else value
        if self._values[key] == value:
            return
        self._values[key] = value
        row = self.rows[key]
        if reset or (value != o.default) != row.changed:
            self._row(key)
        self._counted()
        if self.on_set is not None:
            self.on_set(key, value)

    def _counted(self) -> None:
        n = sum(self._values[k] != self.defaults[k] for k in self.options)
        self.count.setText(f"{n} changed" if n else "All defaults")

    def show_group(self, group: str) -> None:
        self.pages.setCurrentIndex(self.groups.index(group))
        for g, b in self.tabs.items():
            b.setChecked(g == group)

    def _filtered(self, text: str) -> None:
        text = text.strip().lower()
        hits = dict.fromkeys(self.groups, 0)
        for k, row in self.rows.items():
            show = not text or text in row.words()
            row.setVisible(show)
            hits[self.options[k].group] += show
        for g, b in self.tabs.items():
            b.setEnabled(hits[g] > 0)
        now = self.groups[self.pages.currentIndex()]
        if text and not hits[now] and any(hits.values()):
            self.show_group(next(g for g in self.groups if hits[g]))

    def values(self) -> dict:
        return dict(self._values)

    def load(self, values: dict) -> None:
        """Show other values (an undo, a loaded scene, Revert)."""
        new = {**self.defaults, **{k: v for k, v in values.items() if k in self.options}}
        for k in self.options:
            if new[k] != self._values[k]:
                self._values[k] = new[k]
                self._row(k)
        self._counted()


__all__ = ["OptionForm", "prop_of"]
