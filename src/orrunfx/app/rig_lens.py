# SPDX-License-Identifier: GPL-3.0-or-later
"""The Pose section of the Lens (A6, A7): shown while a character is selected.

The Pose tool toggle (controls on the body), Key pose, Rest pose and Mirror; Onion skins and Live flesh;
the body's pose library (save, apply, remove); and the joints nearest their limits, each with its cause
in plain words. The section only builds widgets and calls the
window's RigControls; the work lives there and in the engine's char_rig_* commands.
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QWidget,
)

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
    views = QWidget()
    vl = QHBoxLayout(views)
    vl.setContentsMargins(0, 0, 0, 0)
    for key, state, act in (("onion", rig.onion, rig.set_onion), ("flesh", rig.flesh_on, rig.set_flesh)):
        b = QPushButton(NAMES[key])
        b.setObjectName(f"rig_{key}")
        b.setCheckable(True)
        b.setChecked(state)
        b.setToolTip(NAMES[f"{key}_tip"])
        b.setEnabled(rig.on)
        b.toggled.connect(act)
        tool.toggled.connect(b.setEnabled)
        vl.addWidget(b)
    vl.addStretch(1)
    panel.body_layout.addWidget(views)
    if rig.on and rig.name == name:
        _library(panel, rig)
    if rig.on and rig.name == name:
        rows = rig.limits_list()
        text = "\n".join(f"{j}: {max(0, round(100 * m))}% room{' · ' + why if why else ''}" for j, m, why in rows)
        note = QLabel(text or "Every joint has room to move.")
    else:
        note = QLabel("Turn on Pose to drag joints, hands and feet on the body.")
    note.setObjectName("faint")
    note.setWordWrap(True)
    panel.body_layout.addWidget(note)
    window.params_layout.addWidget(panel)


def _library(panel: PropPanel, rig) -> None:
    """The body's pose library: pick a pose and Apply (keys it here) or Remove; type a name and Save pose."""
    head = QLabel(NAMES["library"])
    head.setObjectName("faint")
    panel.body_layout.addWidget(head)
    poses = rig.poses()
    pick_row = QWidget()
    pl = QHBoxLayout(pick_row)
    pl.setContentsMargins(0, 0, 0, 0)
    pick = QComboBox()
    pick.setObjectName("rig_pose_pick")
    pick.addItems(poses)
    pick.setPlaceholderText(NAMES["no_poses"])
    pick.setEnabled(bool(poses))
    pl.addWidget(pick, 1)
    for key, act in (("apply_pose", rig.apply_pose), ("delete_pose", rig.delete_pose)):
        b = QPushButton(NAMES[key])
        b.setObjectName(f"rig_{key}")
        b.setToolTip(NAMES[f"{key}_tip"])
        b.setEnabled(bool(poses))
        b.clicked.connect(lambda _=False, act=act: act(pick.currentText()))
        pl.addWidget(b)
    panel.body_layout.addWidget(pick_row)
    save_row = QWidget()
    sl = QHBoxLayout(save_row)
    sl.setContentsMargins(0, 0, 0, 0)
    edit = QLineEdit()
    edit.setObjectName("rig_pose_name")
    edit.setPlaceholderText(NAMES["pose_name"])
    edit.setMaxLength(64)
    sl.addWidget(edit, 1)
    save = QPushButton(NAMES["save_pose"])
    save.setObjectName("rig_save_pose")
    save.setToolTip(NAMES["save_pose_tip"])
    save.clicked.connect(lambda _=False: rig.save_pose(edit.text()))
    edit.returnPressed.connect(lambda: rig.save_pose(edit.text()))
    sl.addWidget(save)
    panel.body_layout.addWidget(save_row)


__all__ = ["fill"]
