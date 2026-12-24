# SPDX-License-Identifier: GPL-3.0-or-later
"""The sidebar's Transform for a shape: its name, location, rotation and scale, as Blender's Object tab has them. A keyed
one shows its edge in the key colour, and an edit keys it at the frame on screen."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGridLayout, QLabel, QPushButton

from ..core.commands import CommandError
from .widgets import PropPanel

ROWS = (("location", "Location", " m", 0.01, 4, "Where its centre is"),
        ("rotation", "Rotation", " °", 1.0, 2, "How it is turned, about X, then Y, then Z"),
        ("scale", "Scale", "", 0.01, 4, "How much bigger or smaller than its own size"))
KEYED = "#7bd88f"


def fill(win, key: str) -> str | None:
    """Add the title and the Transform section of a shape to the sidebar. Returns the node that holds the shape's own
    settings, or None when it has no place of its own (points, a curve set)."""
    try:
        at = win.engine.object_place(key, float(win.slider.value()))
    except CommandError:
        return None
    nodes = win.engine.scene.graph["nodes"]
    from ..core import nodegraph as G

    win._title_row("mesh_cube", "text", win.ops.label(key), G.type_for(nodes[at["base"]]).label.removeprefix("Field "))
    panel = PropPanel("Transform")
    grid = QGridLayout()
    grid.setHorizontalSpacing(8)
    grid.setVerticalSpacing(2)
    grid.setColumnStretch(1, 1)
    row = 0
    for what, word, unit, step, places, tip in ROWS:
        one = what == "scale" and at["even"]
        for i in range(1 if one else 3):
            lab = QLabel(word if one else f"{word} {'XYZ'[i]}" if i == 0 else "XYZ"[i])
            lab.setObjectName("fieldLabel")
            lab.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            lab.setToolTip(tip)
            grid.addWidget(lab, row, 0)
            grid.addWidget(_field(win, key, what, None if one else i, at, unit, step, places, tip), row, 1)
            row += 1
        grid.setRowMinimumHeight(row, 6)
        row += 1
    panel.body_layout.addLayout(grid)
    b = QPushButton("Key at this frame  (I)")
    b.setToolTip("Key its location, rotation and scale at the frame on screen; move on, change it and key again to animate it")
    b.clicked.connect(lambda: win.ops.key())
    panel.body_layout.addWidget(b)
    win.params_layout.addWidget(panel)
    return at["base"]


def _field(win, key: str, what: str, i: int | None, at: dict, unit: str, step: float, places: int, tip: str):
    from .main_window import ScrubSpinBox

    s = ScrubSpinBox()
    s.setDecimals(places)
    s.setRange(1e-4 if what == "scale" and at["even"] else -1e5, 1e5)
    s.setSingleStep(step)
    s.setValue(float(at[what][i or 0]))
    s.setSuffix(unit)
    s.setButtonSymbols(ScrubSpinBox.NoButtons)
    s.setAlignment(Qt.AlignCenter)
    s.setMinimumWidth(60)
    s.setToolTip(f"{tip}\nDrag to scrub (Shift = fine)" + ("\nKeyed: a change is keyed at this frame" if what in at["keyed"] else ""))
    s.setAccessibleName(what + ("" if i is None else f" {'XYZ'[i]}"))
    if what in at["keyed"]:
        s.setStyleSheet(f"QDoubleSpinBox {{ border-left: 3px solid {KEYED}; }}")
    was = s.value()  # as the field rounds it: leaving it alone changes nothing

    def commit() -> None:
        if s.value() == was:
            return
        new = float(s.value()) if i is None else [s.value() if k == i else v for k, v in enumerate(at[what])]
        win._graph_edit("place_object", object=key, frame=float(win.slider.value()), **{what: new})

    s.editingFinished.connect(commit)
    win._lens_spins = getattr(win, "_lens_spins", {})
    win._lens_spins[(key, what, None if i is None else "xyz"[i])] = s
    return s


__all__ = ["fill"]
