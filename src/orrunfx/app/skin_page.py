# SPDX-License-Identifier: GPL-3.0-or-later
"""The Skin page of the Create area: peoples, skin tone, marks, eyes and hair of a character (docs/characters/SKIN.md).

It shows ``character_skin`` and emits edits for ``set_character_skin`` and ``apply_people``, which set the character's skin
nodes, so a slider here and its node in the graph are the same setting. A slider sends its value when it is let go."""

from __future__ import annotations

import copy
from functools import lru_cache

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLabel, QSizePolicy, QSlider, QSpinBox, QToolButton, QVBoxLayout, QWidget

from .slider_field import NumberBox
from .widgets import PropPanel, colour_dialog
from .widgets import WholeSpinBox

GROUPS = ("Skin", "Marks", "Hair and eyes", "Pigment", "Advanced")
CLOSED = ("Pigment", "Advanced")
TICKS = 1000  # across a slider
TONES = tuple(round(i / 9, 3) for i in range(10))  # the swatches, over the whole range of the tone slider
MIXED = ("Pigment", "Advanced", "Skin")  # groups whose nodes' own labels say enough


@lru_cache(1)
def tone_colours() -> tuple[tuple[float, float, float], ...]:
    """The skin colour (sRGB, 0..1) of each swatch."""
    import numpy as np

    from ..character import skin_recipe as R
    from ..character.skin_optics import lab, lab_to_srgb

    got = [np.asarray(lab_to_srgb(lab(R.layer_skin(R.Layer("tone", {**R.TONE, "tone": t, "by": "tone"}))))).reshape(3) for t in TONES]
    return tuple((float(r), float(g), float(b)) for r, g, b in got)


def _chip(colour: QColor, size: int = 14) -> QIcon:
    pm = QPixmap(size, size)
    pm.fill(colour)
    return QIcon(pm)


def _shown(linear) -> QColor:
    """A node's colour (linear light) as the screen shows it."""
    c = [min(max(float(x), 0.0), 1.0) for x in linear]
    return QColor.fromRgbF(*(12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055 for x in c))


def _meant(colour: QColor) -> list[float]:
    """The linear light of a colour picked on the screen."""
    return [round(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4, 4) for x in (colour.redF(), colour.greenF(), colour.blueF())]


def label_of(spec: dict) -> str:
    if spec["group"] in MIXED:
        return spec["label"]
    return spec["id"].replace("_", " ").replace("colour", "color").capitalize()


def wear_now(kept: dict, now: dict, worn: dict | None = None) -> None:
    """Gives the characters of a frame kept from before an edit the skin they have now: a skin moves nothing, so the frame
    itself still holds, and its eyes stay where its own pose has them. ``worn``: what each wears at that frame."""
    for name, entry in kept.items():
        if name in now and entry.get("mesh") and now[name].get("mesh") and len(entry["mesh"]["points"]) == len(now[name]["mesh"]["points"]):
            world = getattr(entry.get("look"), "world", None)
            for k in ("look", "look_error"):
                entry.pop(k, None)
                if k in now[name]:
                    entry[k] = now[name][k]
            look = entry.get("look")
            if hasattr(look, "world"):
                look = entry["look"] = copy.copy(look)
                look.world = world
                there = (worn or {}).get(name)
                if hasattr(there, "skin"):
                    look.on = there


class SkinRow:
    """One setting: a slider with its reading, or a colour button."""

    def __init__(self, page: SkinPage, grid: QGridLayout, row: int, spec: dict):
        self.page, self.spec, self.id = page, spec, spec["id"]
        text = label_of(spec)
        self.label = QLabel(text)
        self.label.setObjectName("fieldLabel")
        self.label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        grid.addWidget(self.label, row, 0)
        self.slider: QSlider | None = None
        self.button: QToolButton | None = None
        self.number: QSpinBox | None = None
        if spec["colour"]:
            self.button = QToolButton()
            self.button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            self.button.setIconSize(QSize(14, 14))
            self.button.setCursor(Qt.CursorShape.PointingHandCursor)
            self.button.setToolTip(spec["help"] or text)
            self.button.setAccessibleName(text)
            self.button.clicked.connect(self._pick)
            grid.addWidget(self.button, row, 1, 1, 2)
        elif self.id.endswith("_seed"):  # any number at all, which a slider can't hold
            self.number = WholeSpinBox()
            self.number.setRange(0, 2**31 - 1)
            self.number.setToolTip(spec["help"] or text)
            self.number.setAccessibleName(text)
            self.number.setKeyboardTracking(False)
            self.number.valueChanged.connect(self._numbered)
            grid.addWidget(self.number, row, 1, 1, 2)
        else:
            self.slider = QSlider(Qt.Orientation.Horizontal)
            self.slider.setObjectName("shape")
            self.slider.setRange(0, round(spec["max"] - spec["min"]) if spec["whole"] else TICKS)
            self.slider.setToolTip(spec["help"] or text)
            self.slider.setAccessibleName(text)
            self.reading = NumberBox(self.slider, lambda v: self._ticks(v))
            grid.addWidget(self.slider, row, 1)
            grid.addWidget(self.reading, row, 2)
            self.slider.valueChanged.connect(self._moved)
            self.slider.sliderReleased.connect(self._send)
        self.show(spec["value"])

    def show(self, value) -> None:
        self.value = value
        if self.button is not None:
            self.button.setIcon(_chip(_shown(value)))
            self.button.setText(_shown(value).name().upper())
            return
        if self.number is not None:
            self.number.blockSignals(True)
            self.number.setValue(int(value))
            self.number.blockSignals(False)
            return
        if self.slider is None:
            return
        s = self.spec
        self.slider.blockSignals(True)
        self.slider.setValue(round((value - s["min"]) / (s["max"] - s["min"]) * self.slider.maximum()))
        self.slider.blockSignals(False)
        self._read()

    def _read(self) -> None:
        v, unit = self.value, self.spec["unit"]
        self.reading.setText((str(v) if isinstance(v, int) else f"{v:.0f}" if self.spec["max"] > 20 else f"{v:.2f}") + (f" {unit}" if unit else ""))

    def _ticks(self, v: float) -> float:
        s = self.spec
        v = v * {"mm": 1000.0, "cm": 100.0}.get(s["unit"], 1.0)  # a typed length comes in metres
        return (v - s["min"]) / (s["max"] - s["min"]) * (self.slider.maximum() if self.slider is not None else 1)

    def _moved(self, tick: int) -> None:
        s, slider = self.spec, self.slider
        if slider is None:
            return
        v = s["min"] + (s["max"] - s["min"]) * tick / max(slider.maximum(), 1)
        self.value = round(v) if s["whole"] else round(v, 4)
        self._read()
        if not slider.isSliderDown():  # keyboard, wheel or a click on the track
            self._send()

    def _numbered(self, value: int) -> None:
        self.value = value
        self._send()

    def _send(self) -> None:
        self.page.edit({self.id: self.value})

    def _pick(self) -> None:
        d = colour_dialog(_shown(self.value), self.page, self.label.text())
        d.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        d.colorSelected.connect(self.picked)
        d.open()

    def picked(self, colour: QColor) -> None:
        self.show(_meant(colour))
        self._send()


class SkinPage(QWidget):
    edited = Signal(str, dict)  # character, {slider id: value}
    peoplePicked = Signal(dict)  # apply_people's arguments

    def __init__(self):
        super().__init__()
        self.name: str | None = None
        self.rows: dict[str, SkinRow] = {}
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)
        self.note = QLabel()
        self.note.setObjectName("faint")
        self.note.setWordWrap(True)
        v.addWidget(self.note)
        self.body = QWidget()
        b = QVBoxLayout(self.body)
        b.setContentsMargins(0, 0, 0, 0)
        b.setSpacing(8)
        v.addWidget(self.body)
        b.addWidget(self._peoples())
        self.groups: dict[str, tuple[PropPanel, QGridLayout]] = {}
        for g in GROUPS:
            box = PropPanel(g, g not in CLOSED)
            if g == "Skin":
                box.body_layout.addLayout(self._swatches())
            grid = QGridLayout()
            grid.setHorizontalSpacing(8)
            grid.setVerticalSpacing(4)
            grid.setColumnStretch(1, 1)
            box.body_layout.addLayout(grid)
            b.addWidget(box)
            self.groups[g] = box, grid

    def _peoples(self) -> PropPanel:
        box = PropPanel("People")
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(1, 1)
        self.people = [QComboBox(), QComboBox(), QComboBox()]
        self.weights = [WholeSpinBox(), WholeSpinBox(), WholeSpinBox()]
        for i, (c, w) in enumerate(zip(self.people, self.weights, strict=True)):
            c.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            c.setMinimumContentsLength(8)
            text = ("People", "Blend with", "And with")[i]
            c.setToolTip("Who to draw the skin, marks, eyes and hair from")
            c.setAccessibleName(text)
            w.setRange(0, 100)
            w.setValue(100 if i == 0 else 50)
            w.setSuffix(" %")
            w.setToolTip("How much of this people is in the blend")
            w.setAccessibleName(f"{text}, share")
            grid.addWidget(self._field(text), i, 0)
            grid.addWidget(c, i, 1)
            grid.addWidget(w, i, 2)
        self.seed = WholeSpinBox()
        self.seed.setRange(0, 1_000_000)
        self.seed.setToolTip("Each number is another person; the same number is always the same one")
        self.seed.setAccessibleName("Person")
        grid.addWidget(self._field("Person"), 3, 0)
        grid.addWidget(self.seed, 3, 1, 1, 2)
        self.shape = QCheckBox("Include Body Shape")
        self.shape.setChecked(True)
        self.shape.setToolTip("Also move the body sliders this people has, such as an orc's shoulders")
        grid.addWidget(self.shape, 4, 1, 1, 2)
        box.body_layout.addLayout(grid)
        row = QHBoxLayout()
        row.addStretch(1)
        self.next_btn = QToolButton()
        self.next_btn.setText("Other Person")
        self.next_btn.setToolTip("Draw the next person from the same peoples")
        self.next_btn.clicked.connect(self.another)
        self.apply_btn = QToolButton()
        self.apply_btn.setText("Apply")
        self.apply_btn.setObjectName("primary")
        self.apply_btn.setToolTip("Draw this person; every value lands on the sliders below")
        self.apply_btn.clicked.connect(self.apply)
        row.addWidget(self.next_btn)
        row.addWidget(self.apply_btn)
        box.body_layout.addLayout(row)
        return box

    def _field(self, text: str) -> QLabel:
        lab = QLabel(text)
        lab.setObjectName("fieldLabel")
        lab.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return lab

    def _swatches(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(2)
        self.swatches: list[QToolButton] = []
        for i, t in enumerate(TONES, 1):
            b = QToolButton()
            b.setIconSize(QSize(16, 16))
            b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            b.setMinimumWidth(18)
            b.setStyleSheet("padding: 2px 0;")
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setToolTip(f"Skin tone {i} of {len(TONES)}")
            b.setAccessibleName(f"Skin tone {i} of {len(TONES)}")
            b.clicked.connect(lambda _=False, t=t: self.edit({"tone": t}))
            row.addWidget(b, 1)
            self.swatches.append(b)
        return row

    # -- data -----------------------------------------------------------------------------------------------------
    def set_skin(self, name: str | None, skin: dict, peoples: dict) -> None:
        """skin: character_skin(name), or {"error": why}; peoples: list_peoples()["peoples"]."""
        self.name = name
        rows = skin.get("sliders") or []
        self.body.setVisible(bool(rows))
        shared = skin.get("shared_with") or []
        self.note.setText(skin.get("error") or (f"Shared with {len(shared)} more. A change here makes this character's own." if shared else ""))
        self.note.setVisible(bool(self.note.text()))
        if not rows:
            return
        if self.swatches[0].icon().isNull():
            for b, rgb in zip(self.swatches, tone_colours(), strict=True):
                b.setIcon(_chip(QColor.fromRgbF(*(min(max(c, 0.0), 1.0) for c in rgb)), 16))
        for r in rows:
            if r["id"] in self.rows:
                self.rows[r["id"]].spec = r
                self.rows[r["id"]].show(r["value"])
            else:
                grid = self.groups[r["group"]][1]
                self.rows[r["id"]] = SkinRow(self, grid, grid.rowCount(), r)
        ids = [(k, p["label"]) for k, p in peoples.items()]
        for i, c in enumerate(self.people):
            want = ([("", "Nobody")] if i else []) + ids
            if [(c.itemData(k), c.itemText(k)) for k in range(c.count())] != want:
                now = c.currentData()
                c.clear()
                for k, text in want:
                    c.addItem(text, k)
                c.setCurrentIndex(max(0, c.findData(now if now is not None else "human" if i == 0 else "")))

    # -- intent ---------------------------------------------------------------------------------------------------
    def edit(self, values: dict) -> None:
        if self.name:
            self.edited.emit(self.name, values)

    def mix(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for c, w in zip(self.people, self.weights, strict=True):
            if c.currentData() and w.value():
                out[c.currentData()] = out.get(c.currentData(), 0.0) + w.value() / 100.0
        return out

    def apply(self) -> None:
        if self.name and self.mix():
            age = self.rows["age"].value if "age" in self.rows else 30.0
            self.peoplePicked.emit({"name": self.name, "people": self.mix(), "seed": self.seed.value(), "age": age, "shape": self.shape.isChecked()})

    def another(self) -> None:
        self.seed.setValue(self.seed.value() + 1)
        self.apply()
