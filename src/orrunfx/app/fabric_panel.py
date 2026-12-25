# SPDX-License-Identifier: GPL-3.0-or-later
"""The sidebar's Fabric: what a cloth is made of and how stiffly it bends, for all of its panels at once (set_fabric), and how final renders draw it (set_cloth_finish)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QGridLayout, QLabel

from ..cloth import materials as M
from .widgets import PropPanel

FABRIC_TIP = "What the cloth is made of: its weight, stretch, friction and how it folds"
STIFF_TIP = ("How many times its fabric's own stiffness against bending. 1 is the fabric as it is; 100 to 1000 holds its shape "
             "in wide folds, 0.1 hangs softer")  # fmt: skip


def panel(win, name: str) -> PropPanel:
    from .main_window import ScrubSpinBox

    panels = next(g for g in win.engine.scene.garments if g.name == name).panels
    fabrics, stiff = {p.material for p in panels}, {p.stiffness for p in panels}
    box = PropPanel("Fabric")
    grid = QGridLayout()
    grid.setHorizontalSpacing(8)
    grid.setVerticalSpacing(4)
    grid.setColumnStretch(1, 1)

    pick = QComboBox()
    pick.setAccessibleName("Fabric")
    if len(fabrics) > 1:
        pick.addItem("Several", None)
    for m in M.SHEETS:
        pick.addItem(m.replace("_", " ").capitalize(), m)
    pick.setCurrentIndex(0 if len(fabrics) > 1 else pick.findData(next(iter(fabrics))))
    pick.activated.connect(lambda _i: _send(win, name, material=pick.currentData())
                           if pick.currentData() and {pick.currentData()} != fabrics else None)  # fmt: skip

    s = ScrubSpinBox()
    s.setRange(0.01, 1000.0)
    s.setDecimals(2)
    s.setSingleStep(0.1)
    s.setValue(max(stiff))
    s.setSuffix(" ×")
    s.setButtonSymbols(ScrubSpinBox.ButtonSymbols.NoButtons)
    s.setAlignment(Qt.AlignmentFlag.AlignCenter)
    s.setAccessibleName("Stiffness")
    was = s.value()
    s.editingFinished.connect(lambda: _send(win, name, stiffness=s.value()) if s.value() != was else None)

    for row, (word, tip, w) in enumerate((("Fabric", FABRIC_TIP, pick), ("Stiffness", STIFF_TIP, s))):
        lab = QLabel(word)
        lab.setObjectName("fieldLabel")
        lab.setToolTip(tip)
        w.setToolTip(tip)
        grid.addWidget(lab, row, 0)
        grid.addWidget(w, row, 1)
    box.body_layout.addLayout(grid)
    return box


def finish_panel(win, name: str) -> PropPanel:
    """Solidify, Subdivision Surface and stitches, as final renders draw them."""
    from .main_window import ScrubSpinBox

    g = next(g for g in win.engine.scene.garments if g.name == name)
    box = PropPanel("In final renders")
    grid = QGridLayout()
    grid.setHorizontalSpacing(8)
    grid.setVerticalSpacing(4)
    grid.setColumnStretch(1, 1)

    def tick(word: str, on: bool, tip: str, key: str) -> QCheckBox:
        t = QCheckBox(word)
        t.setAccessibleName(word)
        t.setToolTip(tip)
        t.setChecked(on)
        t.toggled.connect(lambda v: win.send("set_cloth_finish", garment=name, **{key: v}))
        return t

    def number(word: str, value: float, lo: float, hi: float, decimals: int, step: float, tip: str, send, suffix: str = "") -> ScrubSpinBox:
        s = ScrubSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(decimals)
        s.setSingleStep(step)
        s.setValue(value)
        s.setSuffix(suffix)
        s.setButtonSymbols(ScrubSpinBox.ButtonSymbols.NoButtons)
        s.setAlignment(Qt.AlignmentFlag.AlignCenter)
        s.setAccessibleName(word)
        s.setToolTip(tip)
        last = [s.value()]

        def done() -> None:
            if s.value() != last[0]:
                last[0] = s.value()
                win.send("set_cloth_finish", garment=name, **send(s.value()))

        s.editingFinished.connect(done)
        return s

    solid = tick("Solidify", g.solidify, "Gives the cloth its thickness", "solidify")
    thick = number("Thickness", g.solid_thickness * 1000, 0.0, 50.0, 1, 0.1, "0 is the fabric's own thickness",
                   lambda v: {"thickness": v / 1000}, " mm")  # fmt: skip
    thick.setSpecialValueText("Fabric's own")
    offset = number("Offset", g.solid_offset, -1.0, 1.0, 2, 0.1, "Where the thickness goes: -1 inwards, 0 to both sides, 1 outwards",
                    lambda v: {"offset": v})  # fmt: skip
    rim = tick("Rim", g.solid_rim, "Closes the hems with a rolled edge", "rim")
    levels = number("Subdivisions", g.subdivisions, 0, 4, 0, 1, "How often each triangle is split and smoothed",
                    lambda v: {"subdivisions": int(v)})  # fmt: skip
    stitches = tick("Stitches", g.render_stitches, "Draws the topstitching on the seams as thread", "stitches")
    for w in (thick, offset, rim):
        w.setEnabled(g.solidify)
        solid.toggled.connect(w.setEnabled)
    grid.addWidget(solid, 0, 0, 1, 2)
    for row, (word, w) in enumerate((("Thickness", thick), ("Offset", offset)), 1):
        lab = QLabel(word)
        lab.setObjectName("fieldLabel")
        grid.addWidget(lab, row, 0)
        grid.addWidget(w, row, 1)
    grid.addWidget(rim, 3, 1)
    lab = QLabel("Subdivisions")
    lab.setObjectName("fieldLabel")
    grid.addWidget(lab, 4, 0)
    grid.addWidget(levels, 4, 1)
    grid.addWidget(stitches, 5, 0, 1, 2)
    box.body_layout.addLayout(grid)
    return box


def _send(win, name: str, **what) -> None:
    """The cloth starts over with its new fabric: the old drape is not what it would do."""
    target = win.slider.value()
    win.cancel_cook()
    win.stop()
    win.send("set_fabric", garment=name, **what)
    win._scene_changed(target)


__all__ = ["finish_panel", "panel"]
