# SPDX-License-Identifier: GPL-3.0-or-later
"""The sidebar's Transform for a shape: its name, location, rotation and scale, as Blender's Object tab has them. A keyed
one shows its edge in the key colour, and an edit keys it at the frame on screen."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QGridLayout, QHBoxLayout, QLabel, QPushButton

from ..core import scene_objects as SO
from ..core.commands import CommandError
from .theme import TOKENS
from .widgets import PropPanel

ROWS = (("location", "Location", " m", 0.01, 4, "Where its centre is"),
        ("rotation", "Rotation", " °", 1.0, 2, "How it is turned, about X, then Y, then Z"),
        ("scale", "Scale", "", 0.01, 4, "How much bigger or smaller than its own size"))


def fill(win, key: str, under=None) -> str | None:
    """Add the title, the Transform and the Look sections of a shape to the sidebar. Returns the node that holds the shape's own
    settings, or None when it has no place of its own (points, a curve set). ``under(base)`` adds what comes right under the
    Transform."""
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
    b = QPushButton("Insert Keyframe  (I)")
    b.setToolTip("Key its location, rotation and scale at the frame on screen; move on, change it and key again to animate it")
    b.clicked.connect(lambda: win.ops.key())
    panel.body_layout.addWidget(b)
    win.params_layout.addWidget(panel)
    if under is not None:
        under(at["base"])
    from . import look_panel, move_view

    if not win.ops.is_empty(key):
        win.params_layout.addWidget(look_panel.panel(win, key, None))
    win.params_layout.addWidget(move_view.section(win, key))
    from . import attach_panel

    if (rel := attach_panel.panel(win, key)) is not None:
        win.params_layout.addWidget(rel)
    from . import constraint_panel

    if (rel := constraint_panel.panel(win, key)) is not None:
        win.params_layout.addWidget(rel)
    if any(s.type == "field" for s in G.type_for(nodes[at["base"]]).outputs):
        win.params_layout.addWidget(_physics(win, key))
    return at["base"]


def _simulated(scene) -> bool:
    return any(getattr(scene, k, None) for k in ("rigid_boxes", "breakables", "fluids", "garments", "straps", "liquid_bodies", "gas_domains", "mpm_bodies", "hair"))


def _physics(win, key: str) -> PropPanel:
    """The Collides switch, and how much a shape that collides grips."""
    from .main_window import ScrubSpinBox

    mu = SO.records(win.engine.scene.graph).get(key, {}).get("collides")
    panel = PropPanel("Physics")
    tick = QCheckBox("Collision")
    tick.setChecked(mu is not None)
    tick.setToolTip("Cloth, liquid, smoke and rigid boxes stop at it instead of passing through.\n"
                    "Rigid boxes meet a keyed shape where it is at the first frame")
    tick.clicked.connect(lambda on: win.ops.collides(key, bool(on)))
    panel.body_layout.addWidget(tick)
    win._collides = tick
    if mu is None and _simulated(win.engine.scene):
        off = QLabel("Cloth, liquid and rigid boxes pass through it while this is off")
        off.setObjectName("faint")
        off.setWordWrap(True)
        panel.body_layout.addWidget(off)
    if mu is not None:
        line = QHBoxLayout()
        lab = QLabel("Friction")
        lab.setObjectName("fieldLabel")
        line.addWidget(lab)
        s = ScrubSpinBox()
        s.setRange(0.0, 2.0)
        s.setDecimals(2)
        s.setSingleStep(0.01)
        s.setValue(mu)
        s.setButtonSymbols(ScrubSpinBox.ButtonSymbols.NoButtons)
        s.setAlignment(Qt.AlignmentFlag.AlignCenter)
        s.setAccessibleName("Friction")
        s.setToolTip("How much it grips what lies on it: 0 is ice, 1 is rubber")
        s.editingFinished.connect(lambda: win.ops.collides(key, True, s.value()) if abs(s.value() - mu) > 1e-9 else None)
        line.addWidget(s, 1)
        panel.body_layout.addLayout(line)
    return panel


def _field(win, key: str, what: str, i: int | None, at: dict, unit: str, step: float, places: int, tip: str):
    from .main_window import ScrubSpinBox

    s = ScrubSpinBox()
    s.setDecimals(places)
    s.setRange(1e-4 if what == "scale" and at["even"] else -1e5, 1e5)
    s.setSingleStep(step)
    s.setValue(float(at[what][i or 0]))
    s.setSuffix(unit)
    s.setButtonSymbols(ScrubSpinBox.ButtonSymbols.NoButtons)
    s.setAlignment(Qt.AlignmentFlag.AlignCenter)
    s.setMinimumWidth(60)
    s.setToolTip(f"{tip}\nDrag to scrub (Shift = fine)" + ("\nKeyed: a change is keyed at this frame" if what in at["keyed"] else ""))
    s.setAccessibleName(what + ("" if i is None else f" {'XYZ'[i]}"))
    if what in at["keyed"]:
        s.setStyleSheet(f"QDoubleSpinBox {{ border-left: 3px solid {TOKENS['state.cached']}; }}")
    axis = None if i is None else "xyz"[i]
    was = win._sent.get((key, what, axis), s.value()) if win.pending else s.value()  # as the field rounds it: leaving it alone changes nothing

    def commit() -> None:
        nonlocal was
        if s.value() == was:
            return
        was = s.value()
        try:
            now = at if win.pending else win.engine.object_place(key, float(win.slider.value()))  # (the panel may be a step behind)
        except CommandError:  # it was deleted meanwhile
            win.notice(f"{win.ops.label(key)} no longer exists")
            return
        new = float(s.value()) if i is None else win.typed_over(key, what, now[what], i, s.value())
        win._graph_edit("place_object", object=key, frame=float(win.slider.value()), **{what: new})

    s.editingFinished.connect(commit)
    win.show_sent(s, key, what, axis)
    win.setting_fields.track_spin(s, None, s.accessibleName().capitalize(), 1.0 if what == "scale" else 0.0)
    win._lens_spins = getattr(win, "_lens_spins", {})
    win._lens_spins[(key, what, axis)] = s
    return s


__all__ = ["fill"]
