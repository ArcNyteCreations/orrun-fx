# SPDX-License-Identifier: GPL-3.0-or-later
"""The Lens's tabbed trays (bible v3 section 6, owner 2026-12-20 "trays with tabs to sort them").

A column of tabs down the Lens's left edge, one per tray: the object's own data (its type's settings, Pose for a
character, Live), then OBJECT, TRANSFORM, VISIBILITY, DISPLAY and CUSTOM from the property schema
(scene/object_props.py), and NODES (the Graph chain that makes it). The filter field at the top (``/``) searches
every tray: tabs without a match dim and the page jumps to the first tray that has one. The footer switches
between All and Changed only, with the count of changed settings.

On every schema value: a white bar when it differs from its default, and a right-click menu: Reset to default,
Copy data path, Docs for this setting (F1 shows the same). Type settings keep their key diamonds and keyframe menu
(main_window._anim_decor).
The widget only shows and asks; MainWindow sends set_object_props.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QColor, QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QSizePolicy,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from ..core.params import choice_name
from ..scene import object_props as OP
from . import slider_field
from .widgets import PropPanel
from .theme import TOKENS

TRAY_ICONS = {"DATA": "object_data", "OBJECT": "properties", "TRANSFORM": "empty_axis", "VISIBILITY": "hide_off",
              "DISPLAY": "shading_texture", "CUSTOM": "text", "NODES": "nodetree"}
TRAY_WORDS = {"DATA": "Data", "OBJECT": "Object", "TRANSFORM": "Transform", "VISIBILITY": "Visibility",
              "DISPLAY": "Display", "CUSTOM": "Custom", "NODES": "Nodes"}


def data_path(name: str, key: str) -> str:
    return f'objects["{name}"].props.{key}'


class PropRow(QWidget):
    """One schema setting: changed bar, label, editor. ``on_set(key, value)``; None resets it."""

    def __init__(self, p: OP.PropDef, value, changed: bool, name: str, on_set: Callable[[str, object], None]):
        super().__init__()
        self.p, self.name, self.on_set = p, name, on_set
        self.changed = changed
        self.setObjectName(f"lensProp_{p.key}")
        self.setToolTip(f"{p.help or p.label}\nBlender: Object.{p.blender}")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.bar = QFrame()
        self.bar.setObjectName("lensChangedBar")
        self.bar.setFixedWidth(2)
        lay.addWidget(self.bar)
        self.label = QLabel("" if p.kind == "bool" else p.label)  # a check box carries its own name, as in Blender
        self.label.setMinimumWidth(88)
        lay.addWidget(self.label)
        self.was = self.said = list(value) if isinstance(value, tuple) else value  # the scene's value, and the last one given
        self.editor = self._editor(value)
        self.editor.setAccessibleName(p.label)
        lay.addWidget(self.editor, 1)
        self.mark(changed)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(lambda pos: self.menu().exec(self.mapToGlobal(pos)))

    def words(self) -> str:
        return f"{self.p.label} {self.p.key} {self.p.section} {self.p.blender}".lower()

    def mark(self, changed: bool) -> None:
        """The bar in front of a value that is not the default."""
        self.changed = changed
        self.bar.setStyleSheet(f"background: {TOKENS['active']};" if changed else "background: transparent;")

    def show_value(self, v, changed: bool) -> None:
        """Another value from outside (an undo, a reset). The field stays the same widget, so the keyboard stays in it."""
        self.was = self.said = v
        w = self.editor
        with QSignalBlocker(w):
            if isinstance(w, QCheckBox):
                w.setChecked(bool(v))
            elif isinstance(w, QSpinBox):
                w.setValue(int(v))
            elif isinstance(w, QDoubleSpinBox):
                w.setValue(float(v))
            elif isinstance(w, QComboBox):
                w.setCurrentIndex(self.p.options.index(v))
            elif isinstance(w, QLineEdit):
                w.setText(str(v))
        self.mark(changed)

    def _tell(self, now) -> None:
        """Typed: pass it on, but not when it is what the setting has."""
        if now != self.was or now != self.said:
            self.said = now
            self.on_set(self.p.key, now)

    def _editor(self, v) -> QWidget:
        p, k = self.p, self.p.kind
        if k == "bool":
            w = QCheckBox(p.label)
            w.setChecked(bool(v))
            w.toggled.connect(lambda on: self.on_set(p.key, on))
            return w
        if k == "int":
            ib = QSpinBox()
            ib.setRange(int(max(p.lo, -2**31)), int(min(p.hi, 2**31 - 1)))
            ib.setValue(int(v))
            ib.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)  # the painted arrows left no room for the number
            self._range(ib)
            ib.editingFinished.connect(lambda: self._tell(ib.value()))
            return ib
        if k == "float":
            fb = QDoubleSpinBox()
            fb.setRange(max(p.lo, -1e9), min(p.hi, 1e9))
            fb.setDecimals(p.decimals)
            fb.setSingleStep(p.step)
            fb.setValue(float(v))
            fb.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
            self._range(fb)
            fb.editingFinished.connect(lambda: self._tell(fb.value()))
            return fb
        if k in ("vec3", "bvec3"):
            box = QWidget()
            hl = QHBoxLayout(box)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.setSpacing(4)
            checks: list[QCheckBox] = []
            spins: list[QDoubleSpinBox] = []
            for i, axis in enumerate("XYZ"):
                if k == "bvec3":
                    cb = QCheckBox(axis)
                    cb.setChecked(bool(v[i]))
                    cb.toggled.connect(lambda _on: self.on_set(p.key, [x.isChecked() for x in checks]))
                    checks.append(cb)
                    hl.addWidget(cb)
                else:
                    sb = QDoubleSpinBox()
                    sb.setRange(-1e6, 1e6)
                    sb.setDecimals(3)
                    sb.setValue(float(v[i]))
                    sb.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
                    sb.setAccessibleName(f"{p.label} {axis}")
                    sb.editingFinished.connect(lambda: self._tell([x.value() for x in spins]))
                    spins.append(sb)
                    hl.addWidget(sb)
            return box
        if k == "enum":
            cbx = QComboBox()
            cbx.addItems(list(p.names or map(choice_name, p.options)))
            cbx.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)  # as narrow as the panel
            cbx.setMinimumContentsLength(6)
            cbx.setCurrentIndex(p.options.index(v))
            cbx.currentIndexChanged.connect(lambda i: self.on_set(p.key, p.options[i]))
            return cbx
        if k == "colour":
            col = QColor.fromRgbF(*v)
            ce = QLineEdit(col.name(QColor.NameFormat.HexArgb))
            ce.setToolTip("Tint in the Color view, as #AARRGGBB")
            ce.editingFinished.connect(lambda: self._colour(ce.text()))
            return ce
        te = QLineEdit(str(v))
        te.setMaxLength(p.most)
        te.editingFinished.connect(lambda: self._tell(te.text()))
        return te

    def _range(self, spin: QSpinBox | QDoubleSpinBox) -> None:
        """Its unit, the word for its lowest number, and a slider when it has a usual range."""
        spin.setMinimumWidth(44)
        if self.p.off:
            spin.setSpecialValueText(self.p.off)
        if self.p.unit:
            spin.setSuffix(self.p.unit if self.p.unit in ("%", "°") else f" {self.p.unit}")
        if self.p.usual:
            slider_field.slider(spin, *self.p.usual)

    def _colour(self, text: str) -> None:
        c = QColor(text.strip())
        if c.isValid():
            self.on_set(self.p.key, [c.redF(), c.greenF(), c.blueF(), c.alphaF()])

    def menu(self) -> QMenu:
        m = QMenu(self)
        m.addSection(self.p.label)
        a = m.addAction("Reset to Default", lambda: self.on_set(self.p.key, None))
        a.setEnabled(self.changed)
        m.addAction("Copy Data Path", lambda: QGuiApplication.clipboard().setText(data_path(self.name, self.p.key)))
        m.addAction("Docs for This Setting  (F1)", self.docs)
        return m

    def docs(self) -> None:
        QToolTip.showText(self.mapToGlobal(self.rect().center()), self.toolTip(), self)

    def keyPressEvent(self, e) -> None:
        if e.key() == Qt.Key.Key_F1:
            self.docs()
        else:
            super().keyPressEvent(e)


class LensTrays(QWidget):
    """The tab column and the tray pages. Built fresh for each object the Lens shows (MainWindow._fill_params)."""

    def __init__(self, name: str, kind: str, info: dict, on_set: Callable[[dict], None], state: dict):
        super().__init__()
        self.setObjectName("lensTrays")
        self.name, self.kind, self.state = name, kind, state
        self.on_set = on_set
        self._rows: dict[str, list[PropRow]] = {}  # tray -> its rows, made when the tray is first looked at (a filter looks at all)
        self._to_make: dict[str, Callable[[], None]] = {}
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)
        self.filter = QLineEdit()
        self.filter.setObjectName("lensFilter")
        self.filter.setPlaceholderText("Filter settings  ( / )")
        self.filter.setClearButtonEnabled(True)
        outer.addWidget(self.filter)
        self.none = QLabel("")
        self.none.setObjectName("faint")
        self.none.setWordWrap(True)
        self.none.hide()
        outer.addWidget(self.none)
        mid = QHBoxLayout()
        mid.setSpacing(4)
        self.tab_bed = QWidget()
        self.tab_col = QVBoxLayout(self.tab_bed)
        self.tab_col.setContentsMargins(0, 0, 0, 0)
        self.tab_col.setSpacing(2)
        mid.addWidget(self.tab_bed)
        self.on_tray: Callable[[], None] | None = None  # another tray shows, or the filter changed which have rows
        self.pages = QStackedWidget()
        # the card is as wide as the side allows: a wide tray (three spin boxes in a row) squeezes its fields
        # instead of running past the card's edge (real-app shot, B9: values were cut off on the right)
        self.pages.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        mid.addWidget(self.pages, 1)
        outer.addLayout(mid, 1)
        foot = QHBoxLayout()
        self.changed_btn = QToolButton()
        self.changed_btn.setObjectName("lensChangedOnly")
        self.changed_btn.setCheckable(True)
        self.changed_btn.setText("Changed Only")
        self.changed_btn.setToolTip("Show only settings changed from their defaults")
        self.count = QLabel("")
        self.count.setObjectName("lensChangedCount")
        foot.addWidget(self.changed_btn)
        foot.addStretch(1)
        foot.addWidget(self.count)
        outer.addLayout(foot)
        self.tabs: dict[str, QToolButton] = {}
        self.data_page = self._page("DATA")
        self.data_layout = self._lay(self.data_page)
        values, changed = info["values"], set(info["changed"])
        self.n_changed = len(changed)
        for tray in OP.trays(kind):
            self._page(tray.key)
            self._to_make[tray.key] = partial(self._make, tray, values, changed)
        self.nodes_page = self._page("NODES")
        self.filter.setText(state.get("filter", ""))
        self.filter.textChanged.connect(self._filtered)
        self.changed_btn.setChecked(bool(state.get("changed_only")))
        self.changed_btn.toggled.connect(self._filtered)
        self.count.setText(f"{self.n_changed} changed" if self.n_changed else "All defaults")
        self.show_tray(state.get("tray", "DATA") if state.get("tray") in self.tabs else "DATA")
        self._filtered()
        sc = QShortcut(QKeySequence("/"), self, context=Qt.ShortcutContext.WidgetWithChildrenShortcut)
        sc.activated.connect(lambda: (self.filter.setFocus(), self.filter.selectAll()))

    @property
    def rows(self) -> dict[str, list[PropRow]]:
        """Every tray's rows, all of them made."""
        for make in list(self._to_make.values()):
            make()
        return self._rows

    def _make(self, tray, values: dict, changed: set) -> None:
        """The rows of one tray."""
        del self._to_make[tray.key]
        page = self.pages.findChild(QWidget, f"lensTray_{tray.key}")
        assert page is not None
        lay = self._lay(page)
        rows = self._rows[tray.key] = []
        for section, props in tray.sections.items():
            panel = PropPanel(section)
            for p in props:
                if p.key not in values:
                    continue  # an edit on its way gave the name to another kind of thing: the panel is filled again after it
                row = PropRow(p, values[p.key], p.key in changed, self.name, lambda k, v: self.on_set({k: v}))
                panel.body_layout.addWidget(row)
                rows.append(row)
            lay.addWidget(panel)
        if tray.key == "CUSTOM":
            self._custom(lay, values.get(OP.CUSTOM_KEY) or {})
        lay.addStretch(1)

    @staticmethod
    def _lay(page: QWidget) -> QVBoxLayout:
        lay = page.layout()
        assert isinstance(lay, QVBoxLayout)
        return lay

    def _page(self, key: str) -> QWidget:
        page = QWidget()
        page.setObjectName(f"lensTray_{key}")
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.pages.addWidget(page)
        from .widgets import icon_button

        b = icon_button(TRAY_ICONS.get(key, "properties"), TRAY_WORDS.get(key, key.title()), checkable=True,
                        object_name="lensTab")
        b.setProperty("tray", key)
        b.clicked.connect(lambda _=False, k=key: self.show_tray(k))
        self.tab_col.addWidget(b)
        self.tabs[key] = b
        if key == "NODES":
            self.tab_col.addStretch(1)
        return page

    def _custom(self, lay, custom: dict) -> None:
        """Custom properties: one row each (number or text) with a remove button, and an Add row."""
        panel = PropPanel("Custom Properties")
        grid = QGridLayout()
        for i, (k, v) in enumerate(sorted(custom.items())):
            grid.addWidget(QLabel(k), i, 0)
            e = QLineEdit(str(v))
            e.setObjectName("lensCustomValue")
            e.editingFinished.connect(lambda k=k, e=e: self.on_set({OP.CUSTOM_KEY: {k: _num_or_text(e.text())}}))
            grid.addWidget(e, i, 1)
            x = QPushButton("×")
            x.setObjectName("lensCustomRemove")
            x.setToolTip(f"Remove {k}")
            x.clicked.connect(lambda _=False, k=k: self.on_set({OP.CUSTOM_KEY: {k: None}}))
            grid.addWidget(x, i, 2)
        panel.body_layout.addLayout(grid)
        add = QHBoxLayout()
        self.custom_name = QLineEdit()
        self.custom_name.setObjectName("lensCustomName")
        self.custom_name.setPlaceholderText("name")
        self.custom_value = QLineEdit()
        self.custom_value.setObjectName("lensCustomNew")
        self.custom_value.setPlaceholderText("value")
        b = QPushButton("Add")
        b.setObjectName("lensCustomAdd")
        b.clicked.connect(self._add_custom)
        for w in (self.custom_name, self.custom_value, b):
            add.addWidget(w)
        panel.body_layout.addLayout(add)
        lay.addWidget(panel)

    def _add_custom(self) -> None:
        n = self.custom_name.text().strip()
        if n:
            self.on_set({OP.CUSTOM_KEY: {n: _num_or_text(self.custom_value.text())}})

    def dock(self, on_tray: Callable[[], None]) -> None:
        """The Stage's sidebar shows the tabs in its own column: this one's goes away."""
        self.on_tray = on_tray
        self.tab_bed.hide()

    def show_tray(self, key: str) -> None:
        self.state["tray"] = key
        if key in self._to_make:
            self._to_make[key]()
        page = self.pages.findChild(QWidget, f"lensTray_{key}")
        if page is not None:
            self.pages.setCurrentWidget(page)
        for k, b in self.tabs.items():
            b.setChecked(k == key)
        if self.on_tray is not None:
            self.on_tray()

    def all_rows(self) -> list[PropRow]:
        return [r for rows in self.rows.values() for r in rows]

    def _filtered(self, *_a) -> None:
        text = self.filter.text().strip().lower()
        self.state["filter"] = self.filter.text()
        only = self.changed_btn.isChecked()
        self.state["changed_only"] = only
        hits: dict[str, int] = {}
        for tray, rows in (self.rows if text or only else self._rows).items():  # with no filter all that is not made yet shows
            n = 0
            for r in rows:
                show = (not text or text in r.words()) and (not only or r.changed)
                r.setVisible(show)
                n += show
            hits[tray] = n
            page = self.pages.findChild(QWidget, f"lensTray_{tray}")
            for panel in page.findChildren(PropPanel) if page is not None else []:
                inner = [w for w in panel.findChildren(PropRow)]
                if inner:
                    panel.setVisible(any(not w.isHidden() for w in inner))
        for k, b in self.tabs.items():
            b.setEnabled(not (text or only) or hits.get(k, 1) > 0 or k == "DATA")
        self.none.setText(f"No setting here is called “{self.filter.text().strip()}”. Clear the box to see them all" if text else
                          "Nothing here is changed from its default")
        self.none.setVisible(bool(text or only) and not any(hits.values()))
        if (text or only) and hits.get(self.state.get("tray"), 0) == 0:
            first = next((k for k in self.rows if hits.get(k)), None)
            if first:
                self.show_tray(first)
        if self.on_tray is not None:
            self.on_tray()

    def trays_of(self, key: str) -> str | None:
        """Which tray holds a setting (the coverage test walks this)."""
        return next((t for t, rows in self.rows.items() if any(r.p.key == key for r in rows)), None)


def _num_or_text(s: str):
    s = s.strip()
    try:
        f = float(s)
    except ValueError:
        return s
    if f != f or f in (float("inf"), float("-inf")):  # "nan", "inf": text, never a number the file can't hold
        return s
    return int(f) if f.is_integer() and "." not in s else f




__all__ = ["LensTrays", "PropRow", "data_path"]
