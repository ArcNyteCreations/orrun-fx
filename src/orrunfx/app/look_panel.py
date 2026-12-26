# SPDX-License-Identifier: GPL-3.0-or-later
"""The sidebar's Material: what an object is made of to look at (its material, colour, roughness and metal), the same in the
view and in every render (core/scene_objects.py keeps it)."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QComboBox, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QToolButton

from ..core import scene_objects as SO
from .widgets import PropPanel, pick_colour

KINDS = {"rigid_box": "plastic", "garment": None, "metal_sheet": "sheet_steel"}  # simulated objects with a look, and their own material
OWN = "Default"  # no library material chosen: the look it came with


def panel(win, key: str, default: str | None) -> PropPanel:
    """The Material section of the object ``key``; ``default``: the library material it has while none is chosen (None: its own)."""
    from .main_window import ScrubSpinBox, _to_the_view

    look = SO.look(win.engine.scene.graph, key)
    base = win.viewport.render_look().material(look.get("material", default) or "plastic")
    box = PropPanel("Material")
    grid = QGridLayout()
    grid.setHorizontalSpacing(8)
    grid.setVerticalSpacing(4)
    grid.setColumnStretch(1, 1)
    widgets: dict[str, Any] = {"object": key}
    win._look_widgets = widgets

    def row(word: str, tip: str, *what) -> None:
        r = grid.rowCount()
        lab = QLabel(word)
        lab.setObjectName("fieldLabel")
        lab.setToolTip(tip)
        grid.addWidget(lab, r, 0)
        line = QHBoxLayout()
        for w in what:
            w.setToolTip(tip)
            line.addWidget(w, 1 if isinstance(w, (QLineEdit, QComboBox, ScrubSpinBox)) else 0, Qt.AlignmentFlag.AlignVCenter)
        grid.addLayout(line, r, 1)

    pick = widgets["material"] = QComboBox()
    pick.setAccessibleName("Material")
    pick.addItem(OWN, None)
    for m in SO.LOOK_MATERIALS:
        pick.addItem(m.capitalize(), m)
    pick.setCurrentIndex(max(0, pick.findData(look.get("material"))))
    pick.activated.connect(lambda _i: win.ops.look(key, material=pick.currentData()) if pick.currentData() else win.ops.look(key, clear=True))
    row("Preset", "A ready-made material, which brings its own colour. Default: the look it came with", pick)

    now = win.viewport.object_rgb(key, _own_rgb(win, key, default))
    colour = QColor.fromRgbF(*now)
    swatch = widgets["colour"] = QToolButton()
    swatch.setObjectName("lookSwatch")
    swatch.setAccessibleName("Colour")
    swatch.setFixedSize(34, 26)
    swatch.setCursor(Qt.CursorShape.PointingHandCursor)
    swatch.setStyleSheet(f"QToolButton#lookSwatch {{ background: {colour.name()}; border: 1px solid rgba(255,255,255,60); border-radius: 3px; }}")
    text = widgets["hex"] = QLineEdit(colour.name())
    text.setAccessibleName("Colour as #RRGGBB")

    def put(c: QColor) -> None:
        if c.isValid() and c.name() != colour.name():
            win.ops.look(key, colour=[round(c.redF(), 4), round(c.greenF(), 4), round(c.blueF(), 4)])

    def typed() -> None:
        said = text.text().strip()
        code = said.lstrip("#")  # typed with or without its #, or after the one a double-click leaves standing
        c = QColor("#" + code if len(code) in (3, 6) and all(x in "0123456789abcdefABCDEF" for x in code) else said)
        if c.isValid():
            put(c)
        else:
            text.setText(colour.name())
            win.notice(f"{said or 'Nothing'} is no colour: type #RRGGBB, or a name such as red", 4000)

    swatch.clicked.connect(lambda: put(pick_colour(colour, win, "Object colour")))
    text.editingFinished.connect(typed)
    text.returnPressed.connect(lambda: _to_the_view(text))
    row("Colour", "Its colour in the view and in the render: click the box to pick one, or type #RRGGBB or a name such as red", swatch, text)

    for word, prop, tip in (("Roughness", "roughness", "0 is a mirror-smooth surface, 1 is chalky"),
                            ("Metallic", "metallic", "1 is bare metal, 0 is anything else")):
        s = widgets[prop] = ScrubSpinBox()
        s.setRange(0.0, 1.0)
        s.setDecimals(2)
        s.setSingleStep(0.01)
        s.setValue(float(look.get(prop, getattr(base, prop))))
        s.setButtonSymbols(ScrubSpinBox.ButtonSymbols.NoButtons)
        s.setAlignment(Qt.AlignmentFlag.AlignCenter)
        s.setAccessibleName(word)
        was = {prop: win._sent.get((key, "look", prop), s.value()) if win.pending else s.value()}

        def commit(s=s, prop=prop, was=was) -> None:
            if s.value() != was[prop]:
                was[prop] = s.value()
                win.ops.look(key, **{prop: s.value()})

        s.editingFinished.connect(commit)
        win.show_sent(s, key, "look", prop)
        win.setting_fields.track_spin(s, None, word, float(getattr(base, prop)))
        row(word, f"{tip}. It shows in Lit, Rendered and the final render", s)
    box.body_layout.addLayout(grid)
    if look:
        b = widgets["reset"] = QPushButton("Reset Material")
        b.setToolTip("Back to the look it came with")
        b.clicked.connect(lambda: win.ops.look(key, clear=True))
        box.body_layout.addWidget(b)
    return box


def _own_rgb(win, key: str, default: str | None) -> tuple:
    """The colour it is rendered in while nobody chose one."""
    from .theme import TOKENS

    cloth = next((g for g in win.engine.scene.garments if g.name == key and g.panels), None)
    if cloth is not None:
        from ..cloth.materials import sheet

        fabric = cloth.panels[0].material
        return tuple(float(c) ** (1 / 2.2) for c in win.viewport.render_look().material(sheet(fabric).look or fabric).base_color)
    if default is not None:
        return tuple(float(c) ** (1 / 2.2) for c in win.viewport.render_look().material(default).base_color)
    c = QColor(TOKENS["geo.display"])
    return c.redF(), c.greenF(), c.blueF()


__all__ = ["KINDS", "panel"]
