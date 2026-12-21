# SPDX-License-Identifier: GPL-3.0-or-later
"""The Lens's tabbed trays (bible v3 section 6, owner 2026-12-20 "trays with tabs to sort them").

A column of tabs down the Lens's left edge, one per tray: the object's own data (its type's settings, Pose for a
character, Live), then OBJECT, TRANSFORM, VISIBILITY, DISPLAY and CUSTOM from the property schema
(scene/object_props.py), and NODES (the Graph chain that makes it). The filter field at the top (``/``) searches
every tray: tabs without a match dim and the page jumps to the first tray that has one. The footer switches
between All and Changed only, with the count of changed settings.

On every schema value: a white bar when it differs from its default, and a right-click menu: Reset to default,
Copy data path, Docs for this setting (F1 shows the same). Type settings keep their key diamonds and keyframe menu
(main_window._anim_decor) and add "Add to edit box", which puts the field on the object's edit box (kept per kind).
The widget only shows and asks; MainWindow sends set_object_props.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QSettings, Qt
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

from ..scene import object_props as OP
from .widgets import PropPanel

TRAY_ICONS = {"DATA": "object_data", "OBJECT": "properties", "TRANSFORM": "empty_axis", "VISIBILITY": "hide_off",
              "DISPLAY": "shading_texture", "CUSTOM": "properties", "NODES": "nodetree"}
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
        lay.setSpacing(6)
        self.bar = QFrame()
        self.bar.setObjectName("lensChangedBar")
        self.bar.setFixedWidth(2)
        self.bar.setStyleSheet("background: #f2f2f2;" if changed else "background: transparent;")
        lay.addWidget(self.bar)
        self.label = QLabel(p.label)
        self.label.setMinimumWidth(88)
        lay.addWidget(self.label)
        self.editor = self._editor(value)
        lay.addWidget(self.editor, 1)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(lambda pos: self.menu().exec(self.mapToGlobal(pos)))

    def words(self) -> str:
        return f"{self.p.label} {self.p.key} {self.p.section} {self.p.blender}".lower()

    def _editor(self, v) -> QWidget:
        p, k = self.p, self.p.kind
        if k == "bool":
            w = QCheckBox()
            w.setChecked(bool(v))
            w.toggled.connect(lambda on: self.on_set(p.key, on))
            return w
        if k == "int":
            w = QSpinBox()
            w.setRange(int(max(p.lo, -2**31)), int(min(p.hi, 2**31 - 1)))
            w.setValue(int(v))
            w.editingFinished.connect(lambda: self.on_set(p.key, w.value()) if w.value() != v else None)
            return w
        if k == "float":
            w = QDoubleSpinBox()
            w.setRange(max(p.lo, -1e9), min(p.hi, 1e9))
            w.setValue(float(v))
            w.editingFinished.connect(lambda: self.on_set(p.key, w.value()) if w.value() != v else None)
            return w
        if k in ("vec3", "bvec3"):
            box = QWidget()
            hl = QHBoxLayout(box)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.setSpacing(3)
            parts = []
            for i, axis in enumerate("XYZ"):
                if k == "bvec3":
                    c = QCheckBox(axis)
                    c.setChecked(bool(v[i]))
                    c.toggled.connect(lambda _on: self.on_set(p.key, [x.isChecked() for x in parts]))
                else:
                    c = QDoubleSpinBox()
                    c.setRange(-1e6, 1e6)
                    c.setDecimals(3)
                    c.setValue(float(v[i]))
                    c.setAccessibleName(f"{p.label} {axis}")
                    c.editingFinished.connect(lambda: self.on_set(p.key, [x.value() for x in parts])
                                              if [x.value() for x in parts] != list(v) else None)
                parts.append(c)
                hl.addWidget(c)
            box.parts = parts
            return box
        if k == "enum":
            w = QComboBox()
            w.addItems([o.replace("_", " ").capitalize() for o in p.options])
            w.setCurrentIndex(p.options.index(v))
            w.currentIndexChanged.connect(lambda i: self.on_set(p.key, p.options[i]))
            return w
        if k == "colour":
            c = QColor.fromRgbF(*v)
            w = QLineEdit(c.name(QColor.NameFormat.HexArgb))
            w.setToolTip("Object colour as #AARRGGBB")
            w.editingFinished.connect(lambda: self._colour(w.text()))
            return w
        w = QLineEdit(str(v))
        w.setMaxLength(256)
        w.editingFinished.connect(lambda: self.on_set(p.key, w.text()) if w.text() != v else None)
        return w

    def _colour(self, text: str) -> None:
        c = QColor(text.strip())
        if c.isValid():
            self.on_set(self.p.key, [c.redF(), c.greenF(), c.blueF(), c.alphaF()])

    def menu(self) -> QMenu:
        m = QMenu(self)
        m.addSection(self.p.label)
        a = m.addAction("Reset to default", lambda: self.on_set(self.p.key, None))
        a.setEnabled(self.changed)
        m.addAction("Copy data path", lambda: QGuiApplication.clipboard().setText(data_path(self.name, self.p.key)))
        m.addAction("Docs for this setting  (F1)", self.docs)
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
        self.rows: dict[str, list[QWidget]] = {}  # tray -> its rows (filter and Changed only act on them)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)
        self.filter = QLineEdit(objectName="lensFilter")
        self.filter.setPlaceholderText("Filter settings  ( / )")
        self.filter.setClearButtonEnabled(True)
        outer.addWidget(self.filter)
        mid = QHBoxLayout()
        mid.setSpacing(4)
        self.tab_col = QVBoxLayout()
        self.tab_col.setSpacing(2)
        mid.addLayout(self.tab_col)
        self.pages = QStackedWidget()
        # the card is as wide as the side allows: a wide tray (three spin boxes in a row) squeezes its fields
        # instead of running past the card's edge (real-app shot, B9: values were cut off on the right)
        self.pages.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        mid.addWidget(self.pages, 1)
        outer.addLayout(mid, 1)
        foot = QHBoxLayout()
        self.changed_btn = QToolButton(objectName="lensChangedOnly", checkable=True)
        self.changed_btn.setText("Changed only")
        self.changed_btn.setToolTip("Show only settings changed from their defaults")
        self.count = QLabel("", objectName="lensChangedCount")
        foot.addWidget(self.changed_btn)
        foot.addStretch(1)
        foot.addWidget(self.count)
        outer.addLayout(foot)
        self.tabs: dict[str, QToolButton] = {}
        self.data_page = self._page("DATA")
        self.data_layout = self.data_page.layout()
        values, changed = info["values"], set(info["changed"])
        self.n_changed = len(changed)
        for tray in OP.trays(kind):
            page = self._page(tray.key)
            lay = page.layout()
            self.rows[tray.key] = []
            for section, props in tray.sections.items():
                panel = PropPanel(section)
                for p in props:
                    row = PropRow(p, values[p.key], p.key in changed, name, lambda k, v: self.on_set({k: v}))
                    panel.body_layout.addWidget(row)
                    self.rows[tray.key].append(row)
                lay.addWidget(panel)
            if tray.key == "CUSTOM":
                self._custom(lay, values.get(OP.CUSTOM_KEY) or {})
            lay.addStretch(1)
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

    def _page(self, key: str) -> QWidget:
        page = QWidget(objectName=f"lensTray_{key}")
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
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
        panel = PropPanel("Custom properties")
        grid = QGridLayout()
        for i, (k, v) in enumerate(sorted(custom.items())):
            grid.addWidget(QLabel(k), i, 0)
            e = QLineEdit(str(v), objectName="lensCustomValue")
            e.editingFinished.connect(lambda k=k, e=e: self.on_set({OP.CUSTOM_KEY: {k: _num_or_text(e.text())}}))
            grid.addWidget(e, i, 1)
            x = QPushButton("×", objectName="lensCustomRemove")
            x.setToolTip(f"Remove {k}")
            x.clicked.connect(lambda _=False, k=k: self.on_set({OP.CUSTOM_KEY: {k: None}}))
            grid.addWidget(x, i, 2)
        panel.body_layout.addLayout(grid)
        add = QHBoxLayout()
        self.custom_name = QLineEdit(objectName="lensCustomName")
        self.custom_name.setPlaceholderText("name")
        self.custom_value = QLineEdit(objectName="lensCustomNew")
        self.custom_value.setPlaceholderText("value")
        b = QPushButton("Add", objectName="lensCustomAdd")
        b.clicked.connect(self._add_custom)
        for w in (self.custom_name, self.custom_value, b):
            add.addWidget(w)
        panel.body_layout.addLayout(add)
        lay.addWidget(panel)

    def _add_custom(self) -> None:
        n = self.custom_name.text().strip()
        if n:
            self.on_set({OP.CUSTOM_KEY: {n: _num_or_text(self.custom_value.text())}})

    def show_tray(self, key: str) -> None:
        self.state["tray"] = key
        self.pages.setCurrentWidget(self.pages.findChild(QWidget, f"lensTray_{key}"))
        for k, b in self.tabs.items():
            b.setChecked(k == key)

    def all_rows(self) -> list[PropRow]:
        return [r for rows in self.rows.values() for r in rows]

    def _filtered(self, *_a) -> None:
        text = self.filter.text().strip().lower()
        self.state["filter"] = self.filter.text()
        only = self.changed_btn.isChecked()
        self.state["changed_only"] = only
        hits: dict[str, int] = {}
        for tray, rows in self.rows.items():
            n = 0
            for r in rows:
                show = (not text or text in r.words()) and (not only or r.changed)
                r.setVisible(show)
                n += show
            hits[tray] = n
            for panel in self.pages.findChild(QWidget, f"lensTray_{tray}").findChildren(PropPanel):
                inner = [w for w in panel.findChildren(PropRow)]
                if inner:
                    panel.setVisible(any(not w.isHidden() for w in inner))
        for k, b in self.tabs.items():
            b.setEnabled(not (text or only) or hits.get(k, 1) > 0 or k == "DATA")
        if (text or only) and hits.get(self.state.get("tray"), 0) == 0:
            first = next((k for k in self.rows if hits.get(k)), None)
            if first:
                self.show_tray(first)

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


def edit_box_extra(kind: str) -> list[str]:
    """Settings the user added to this kind's edit box (right-click "Add to edit box")."""
    v = QSettings().value(f"stage/editbox/{kind}", [])
    return [str(x) for x in (v if isinstance(v, list) else [v] if v else [])]


def add_to_edit_box(kind: str, key: str) -> None:
    keys = edit_box_extra(kind)
    if key not in keys:
        QSettings().setValue(f"stage/editbox/{kind}", keys + [key])


__all__ = ["LensTrays", "PropRow", "add_to_edit_box", "data_path", "edit_box_extra"]
