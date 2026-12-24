# SPDX-License-Identifier: GPL-3.0-or-later
"""The sidebar's Fabric: what a cloth is made of and how stiffly it bends, for all of its panels at once (set_fabric)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QGridLayout, QLabel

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

    for row, (word, tip, w) in enumerate((("Material", FABRIC_TIP, pick), ("Stiffness", STIFF_TIP, s))):
        lab = QLabel(word)
        lab.setObjectName("fieldLabel")
        lab.setToolTip(tip)
        w.setToolTip(tip)
        grid.addWidget(lab, row, 0)
        grid.addWidget(w, row, 1)
    box.body_layout.addLayout(grid)
    return box


def _send(win, name: str, **what) -> None:
    """The cloth starts over with its new fabric: the old drape is not what it would do."""
    target = win.slider.value()
    win.cancel_cook()
    win.stop()
    win.send("set_fabric", garment=name, **what)
    win._scene_changed(target)


__all__ = ["panel"]
