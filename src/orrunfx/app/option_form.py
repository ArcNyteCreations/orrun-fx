# SPDX-License-Identifier: GPL-3.0-or-later
"""Settings from a table: the Render page (core/render_options.py), the view settings of a camera (core/view_options.py), the
story and the placing questions. A box for each group, as in Blender's properties, one scroll through all of them, and a filter
that leaves only what matches. Rows, the bar on a changed value and the right-click menu are the Lens's own (lens_trays.PropRow)."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QScrollArea, QVBoxLayout, QWidget

from ..core.render_options import TITLES, ending
from ..scene.object_props import PropDef
from . import slider_field
from .lens_trays import PropRow
from .widgets import PropPanel

FAR = 500  # whole numbers with a longer usual range (samples, pixels) are typed: a slider would jump over most of them
LABEL = 150  # px: a longer name is cut and shown whole on hover


def prop_of(key: str, option) -> PropDef:
    s = option.spec
    kind = "text" if s.text else "bool" if s.toggle else "enum" if s.choices else "int" if s.integer else "float"
    usual = slider_field.usual_range(s) if kind in ("int", "float") else None
    if usual and kind == "int" and usual[1] - usual[0] > FAR:
        usual = None
    return PropDef(key, s.label, option.group, option.group, kind, option.default, option.blender, help=s.help, lo=s.min, hi=s.max,
                   unit=s.unit, options=tuple(s.choices), decimals=s.decimals, step=s.step, most=s.max_len, names=option.names,
                   off=option.off, usual=usual)


class OptionForm(QWidget):
    """``options``: {key: Option}. ``on_set(key, value)`` runs on every change; :meth:`values` holds them all. ``shut``: groups
    that start closed. ``inside``: {group: the group whose box it is in}."""

    def __init__(self, options: dict, values: dict, on_set: Callable[[str, object], None] | None = None, name: str = "optionForm",
                 shut: Iterable[str] = (), inside: dict[str, str] | None = None):
        super().__init__()
        self.setObjectName(name)
        self.options, self.on_set = options, on_set
        self.defaults = {k: o.default for k, o in options.items()}
        self._values = {**self.defaults, **{k: v for k, v in values.items() if k in options}}
        self.rows: dict[str, PropRow] = {}
        self.boxes: dict[str, PropPanel] = {}
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.filter = QLineEdit()
        self.filter.setObjectName(f"{name}Filter")
        self.filter.setPlaceholderText("Filter settings")
        self.filter.setClearButtonEnabled(True)
        self.filter.setFocusPolicy(Qt.FocusPolicy.ClickFocus)  # a button that greys out hands the keyboard on: not to here
        self.filter.textChanged.connect(self._filtered)
        lay.addWidget(self.filter)
        page = QWidget()
        self.page_lay = QVBoxLayout(page)
        self.page_lay.setContentsMargins(0, 0, 0, 0)
        self.page_lay.setSpacing(2)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QScrollArea.Shape.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setWidget(page)
        lay.addWidget(area, 1)
        shut = set(shut)
        groups = dict.fromkeys(o.group for o in options.values())
        self.inside = {g: up for g, up in (inside or {}).items() if g in groups}
        groups = dict.fromkeys(x for g in groups for x in (self.inside.get(g, g), g))  # (a box may hold only other boxes)
        for g in groups:
            self.boxes[g] = PropPanel(TITLES.get(g, g) if g in self.inside else g, g not in shut, inner=g in self.inside, keep=g)
            if g not in self.inside:
                self.page_lay.addWidget(self.boxes[g])
        self.page_lay.addStretch(1)
        self._was_open: dict[str, bool] | None = None  # the boxes that were open before the filter
        for k, o in options.items():
            row = self.rows[k] = PropRow(prop_of(k, o), self._values[k], self._values[k] != o.default, "render", self._set)
            tip = o.spec.help or o.spec.label
            row.setToolTip(f"{tip}\nBlender: {o.blender}" if o.blender else tip)
            self.boxes[o.group].body_layout.addWidget(row)
        wide = min(LABEL, max((r.label.sizeHint().width() for r in self.rows.values()), default=0))
        for g, up in sorted(self.inside.items(), key=lambda kv: list(groups).index(kv[0])):  # under the rows of the box it is in
            self.boxes[up].body_layout.addWidget(self.boxes[g])
        for k, r in self.rows.items():  # the fields of every box line up
            deep = 0
            up = options[k].group
            while up in self.inside:
                deep, up = deep + 1, self.inside[up]
            r.label.setFixedWidth(wide - PropPanel.INSET * deep)
            r.label.setVisible(r.p.kind != "bool")  # a check box has the whole row for its name
        foot = QHBoxLayout()
        self.count = QLabel()
        self.count.setObjectName("faint")
        foot.addStretch(1)
        foot.addWidget(self.count)
        lay.addLayout(foot)
        self._shown()

    def _set(self, key: str, value) -> None:
        o = self.options[key]
        reset = value is None
        value = o.default if reset else value
        if self._values[key] == value:
            return
        self._values[key] = value
        if reset:
            self.rows[key].show_value(value, False)
        else:
            self.rows[key].mark(value != o.default)
        self._shown()
        if self.on_set is not None:
            self.on_set(key, value)

    def _around(self, group: str) -> list[str]:
        """A box and every box it lies in."""
        out = [group]
        while out[-1] in self.inside:
            out.append(self.inside[out[-1]])
        return out

    def _shown(self) -> None:
        """The count of changed settings, and which rows their switch turns off."""
        for k, row in self.rows.items():
            o = self.options[k]
            row.editor.setEnabled(self._on(o))
            row.label.setEnabled(self._on(o))
            row.setVisible(self._shows(k))
        for g, box in self.boxes.items():
            box.setVisible(any(self._shows(k) for k, o in self.options.items() if g in self._around(o.group)))
        n = sum(self._values[k] != self.defaults[k] for k in self.options)
        self.count.setText(f"{n} setting{'s' * (n != 1)} changed" if n else "")

    def _on(self, o) -> bool:
        return not o.needs or o.needs not in self._values or bool(self._values[o.needs]) and self._on(self.options[o.needs])

    def _shows(self, key: str) -> bool:
        """Whether a setting has a row now: it matches what is typed in the filter, and is about the kind of file written."""
        text, files = self.filter.text().strip().lower(), getattr(self.options[key], "files", ())
        return (not text or text in self.rows[key].words()) and (not files or ending(str(self._values.get("output", ""))) in files)

    def _filtered(self, text: str) -> None:
        text = text.strip().lower()
        if text and self._was_open is None:
            self._was_open = {g: b.is_open for g, b in self.boxes.items()}
        hits = dict.fromkeys(self.boxes, False)
        for k, row in self.rows.items():
            show = self._shows(k)
            row.setVisible(show)
            for g in self._around(self.options[k].group):
                hits[g] |= show
        for g, box in self.boxes.items():
            box.setVisible(hits[g])
            if text or self._was_open is not None:
                box.toggle.setChecked(bool(text) or (self._was_open or {}).get(g, True))
        if not text:
            self._was_open = None

    def values(self) -> dict:
        return dict(self._values)

    def load(self, values: dict) -> None:
        """Show other values (an undo, a loaded scene)."""
        new = {**self.defaults, **{k: v for k, v in values.items() if k in self.options}}
        for k, v in new.items():
            if v != self._values[k] or v != self.rows[k].said:
                self._values[k] = v
                self.rows[k].show_value(v, v != self.defaults[k])
        self._shown()


__all__ = ["OptionForm", "prop_of"]
