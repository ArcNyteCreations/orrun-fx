# SPDX-License-Identifier: GPL-3.0-or-later
"""The Pose section of the Lens (A6): shown while a character is selected.

The Pose tool toggle (controls on the body), Key pose, Rest pose and Mirror, and the joints nearest
their limits, each with its cause in plain words. The section only builds widgets and calls the
window's RigControls; the work lives there and in the engine's char_rig_* commands.
"""

from __future__ import annotations

from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget

from .rig_controls import NAMES
from .widgets import PropPanel


def fill(window, name: str, obj: dict) -> None:
    """Add the Pose section for ``name`` if it is a character (one call from MainWindow._fill_props)."""
    if obj.get("kind") != "character":
        return
    rig = window.rig
    panel = PropPanel("Pose")
    row = QWidget()
    lay = QHBoxLayout(row)
    lay.setContentsMargins(0, 0, 0, 0)
    tool = QPushButton(NAMES["tool"])
    tool.setCheckable(True)
    tool.setChecked(rig.on)
    tool.setToolTip(NAMES["tool_tip"])
    tool.toggled.connect(rig.set_on)
    lay.addWidget(tool)
    for key, act in (("key", rig.key), ("reset", rig.reset), ("mirror", rig.mirror)):
        b = QPushButton(NAMES[key])
        b.setToolTip(NAMES[f"{key}_tip"])
        b.setEnabled(rig.on)
        b.clicked.connect(lambda _=False, act=act: act())
        tool.toggled.connect(b.setEnabled)
        lay.addWidget(b)
    panel.body_layout.addWidget(row)
    if rig.on and rig.name == name:
        rows = rig.limits_list()
        text = "\n".join(f"{j}: {round(100 * m)}% room{' · ' + why if why else ''}" for j, m, why in rows)
        note = QLabel(text or "Every joint has room to move.")
    else:
        note = QLabel("Turn on Pose to drag joints, hands and feet on the body.")
    note.setObjectName("faint")
    note.setWordWrap(True)
    panel.body_layout.addWidget(note)
    window.params_layout.addWidget(panel)


__all__ = ["fill"]
