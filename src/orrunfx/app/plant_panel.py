# SPDX-License-Identifier: GPL-3.0-or-later
"""The Lens's Plant section: every setting of a Plant node, by part (docs/PLANTS.md).

A part's rows are made when it is opened. What differs from the species is marked and has a button that puts it back. Each change
is one ``plant_set`` command."""

from __future__ import annotations

import json

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QToolButton, QVBoxLayout, QWidget

from ..core.plant_nodes import PART_LABEL, SETTINGS, read_setting
from ..plants.presets import preset
from .widgets import PropPanel

NONE = "Every setting of this plant. A dot marks what you changed."


def word(path: str) -> str:
    _part, name, *i = path.split(".")
    return name.replace("_", " ").capitalize() + (f" {i[0]}" if i else "")


class Row(QWidget):
    """One setting: its name, its value, and a way back to the species' own."""

    def __init__(self, path: str, base, now, send):
        super().__init__()
        self.path, self.base, self.send = path, base, send
        s = SETTINGS[path]
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        changed = now is not None
        v = now if changed else base
        self.name = QLabel(("• " if changed else "") + word(path))
        self.name.setToolTip(f"{path}: {s.help}" if s.help else path)
        lay.addWidget(self.name, 3)
        self.boxes: list = []
        if isinstance(base, bool):
            b = QCheckBox()
            b.setChecked(bool(v))
            b.toggled.connect(lambda on: self.put(bool(on)))
            self.boxes.append(b)
        elif isinstance(base, str):
            if s.choices:
                b = QComboBox()
                b.addItems(s.choices)
                b.setCurrentText(str(v))
                b.textActivated.connect(self.put)
            else:
                b = QLineEdit(str(v))
                b.editingFinished.connect(lambda b=b: b.isModified() and self.put(b.text()))
            self.boxes.append(b)
        elif isinstance(base, tuple):
            for x in v:
                b = self._number(float(x), whole=False)
                b.valueChanged.connect(self._three)
                self.boxes.append(b)
            self.patch = QToolButton()
            self.patch.setFixedSize(16, 16)
            self.patch.setToolTip("Pick the colour")
            self.patch.clicked.connect(self._ask_colour)
            self._colour()
            lay.addWidget(self.patch)
        else:
            b = self._number(float(v), isinstance(base, int))
            b.valueChanged.connect(lambda x: self.put(int(x) if isinstance(self.base, int) else float(x)))
            self.boxes.append(b)
        for b in self.boxes:
            b.setAccessibleName(word(path))
            b.setToolTip(self.name.toolTip())
            lay.addWidget(b, 2)
        self.back = QToolButton()
        self.back.setText("↺")
        self.back.setObjectName("plantBack")
        self.back.setToolTip("Back to the species' own")
        self.back.setEnabled(changed)
        self.back.clicked.connect(lambda: self.put(None))
        lay.addWidget(self.back)

    def _number(self, v: float, whole: bool) -> QDoubleSpinBox:
        b = QDoubleSpinBox()
        b.setRange(-1e6, 1e6)
        b.setKeyboardTracking(False)
        b.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        b.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        b.setDecimals(0 if whole else 4 if abs(v) < 1 else 2)
        b.setSingleStep(1.0 if whole else max(abs(v) * 0.05, 0.001))
        with QSignalBlocker(b):
            b.setValue(v)
        return b

    def _colour(self) -> None:
        c = [min(1.0, max(0.0, b.value())) ** (1 / 2.2) for b in self.boxes]
        self.patch.setStyleSheet(f"background: {QColor.fromRgbF(*c).name()}; border-radius: 3px;")

    def _ask_colour(self) -> None:
        c = [min(1.0, max(0.0, b.value())) ** (1 / 2.2) for b in self.boxes]
        got = QColorDialog.getColor(QColor.fromRgbF(*c), self, word(self.path))
        if got.isValid():
            for b, x in zip(self.boxes, (got.redF(), got.greenF(), got.blueF()), strict=True):
                with QSignalBlocker(b):
                    b.setValue(x**2.2)
            self._three()

    def _three(self) -> None:
        self._colour()
        self.put([b.value() for b in self.boxes])

    def put(self, v) -> None:
        self.send(self.path, v)


class PlantPanel(PropPanel):
    """``open_``: the parts that are open, kept by the window while the section is made again."""

    def __init__(self, node: str, params: dict, send, open_: set, find: list, shape=None):
        super().__init__("Plant")
        self.node, self.open_, self.typed = node, open_, find
        self.send = lambda path, v: send("plant_set", node=node, settings={path: v})
        self.base = preset(params.get("species", "oak"))
        try:
            self.now = json.loads(params.get("settings") or "{}")
        except json.JSONDecodeError:
            self.now = {}
        s = self.base
        about = QLabel(f"{s.name}" + (f" ({s.latin})" if s.latin else "") + f" · {s.tall(s.age):.3g} m at {s.age:g} years")
        about.setWordWrap(True)
        self.body_layout.addWidget(about)
        tip = QLabel(NONE)
        tip.setObjectName("faint")
        tip.setWordWrap(True)
        self.body_layout.addWidget(tip)
        if s.form == "tree" and shape is not None:
            self.shape_btn = QPushButton("Draw and trim branches")
            self.shape_btn.setToolTip("Plant mode: draw branches onto this tree in the shot, or trim them off")
            self.shape_btn.clicked.connect(lambda _=False: shape(node))
            self.body_layout.addWidget(self.shape_btn)
        self.wind_btn = QPushButton("Move in the wind")
        self.wind_btn.setToolTip("This plant sways in the scene's Wind, Fan, Whirlwind and Turbulence forces; without one, in a light breeze of its own")
        self.wind_btn.clicked.connect(lambda _=False: send("plants_wind", node=node))
        self.body_layout.addWidget(self.wind_btn)
        self.find_edit = QLineEdit(find[0])
        self.find_edit.setPlaceholderText("Find a setting")
        self.find_edit.setClearButtonEnabled(True)
        self.find_edit.textChanged.connect(self._find)
        self.body_layout.addWidget(self.find_edit)
        self.found = QWidget()
        self.found_lay = QVBoxLayout(self.found)
        self.found_lay.setContentsMargins(0, 0, 0, 0)
        self.found_lay.setSpacing(3)
        self.body_layout.addWidget(self.found)
        self.parts: dict[str, PropPanel] = {}
        self.rows: dict[str, Row] = {}
        for part, label in PART_LABEL.items():
            if part == "herb" and s.form == "tree" or part == "rules" and s.branching.how != "rules" and self.now.get("branching.how") != "rules":
                continue
            n = sum(k.startswith(part + ".") for k in self.now)
            pp = PropPanel(label + (f" ({n} changed)" if n else ""), open_=part in open_)
            pp.toggle.toggled.connect(lambda on, k=part: self._opened(k, on))
            self.parts[part] = pp
            self.body_layout.addWidget(pp)
            if part in open_:
                self._fill(part)
        self._find(find[0])

    def row(self, path: str) -> Row:
        r = Row(path, read_setting(self.base, path), self.now.get(path), self.send)
        self.rows[path] = r
        return r

    def _fill(self, part: str) -> None:
        lay = self.parts[part].body_layout
        if not lay.count():
            for path in SETTINGS:
                if path.startswith(part + "."):
                    lay.addWidget(self.row(path))

    def _opened(self, part: str, on: bool) -> None:
        if on:
            self.open_.add(part)
            self._fill(part)
        else:
            self.open_.discard(part)

    def _find(self, text: str) -> None:
        self.typed[0] = text
        while self.found_lay.count():
            it = self.found_lay.takeAt(0)
            w = it.widget() if it is not None else None
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        q = text.strip().lower()
        for pp in self.parts.values():
            pp.setVisible(not q)
        self.found.setVisible(bool(q))
        if q:
            hits = [k for k, s in SETTINGS.items() if q in k.replace("_", " ").replace(".", " ") or q in s.help.lower()]
            for k in hits[:30]:
                self.found_lay.addWidget(self.row(k))
            if len(hits) > 30:
                self.found_lay.addWidget(QLabel(f"{len(hits) - 30} more: type more of the name"))
            if not hits:
                self.found_lay.addWidget(QLabel("Nothing by that name"))


def build(window, node: str) -> PlantPanel | None:
    n = window.engine.scene.graph["nodes"].get(node)
    if n is None or n["type"] != "plant":
        return None

    def shape(k: str) -> None:
        window.plant_mode.node = k
        window.edit_mode.set_mode("plant")

    if not hasattr(window, "plant_open"):
        window.plant_open, window.plant_find = {"crown", "leaf"}, [""]
    window.plant_panel = PlantPanel(node, n["params"], window._graph_edit, window.plant_open, window.plant_find, shape)
    return window.plant_panel
