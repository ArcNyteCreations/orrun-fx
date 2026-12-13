# SPDX-License-Identifier: GPL-3.0-or-later
"""The Pose section of the Lens (A6, A7): shown while a character is selected.

The Pose tool toggle (controls on the body), Key pose, Rest pose, Mirror and Flip; Onion skins (how many keys each
side) and Live flesh; Playblast; the muscles of the joint picked last (key an activation by hand, effort from
the motion); the body's pose library (save, apply with a blend slider, remove; other bodies' poses cross over); and the joints nearest their limits, each with its cause
in plain words. The section only builds widgets and calls the
window's RigControls; the work lives there and in the engine's char_rig_* commands.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QSpinBox,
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
    sides = QWidget()  # a second row: the Lens is narrow, and one row of five buttons pushed Flip out of sight
    sl = QHBoxLayout(sides)
    sl.setContentsMargins(0, 0, 0, 0)
    for key, act, into in (("key", rig.key, lay), ("reset", rig.reset, lay), ("mirror", rig.mirror, sl),
                           ("flip", rig.flip, sl)):
        b = QPushButton(NAMES[key])
        b.setObjectName(f"rig_{key}")
        b.setToolTip(NAMES[f"{key}_tip"])
        b.setEnabled(rig.on)
        b.clicked.connect(lambda _=False, act=act: act())
        tool.toggled.connect(b.setEnabled)
        into.addWidget(b)
    lay.addStretch(1)
    sl.addStretch(1)
    panel.body_layout.addWidget(row)
    panel.body_layout.addWidget(sides)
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
    more = QWidget()  # how many onion keys, and the playblast (a row of its own: the Lens is narrow)
    ml = QHBoxLayout(more)
    ml.setContentsMargins(0, 0, 0, 0)
    count = QSpinBox()
    count.setObjectName("rig_onion_count")
    count.setRange(1, 3)
    count.setValue(rig.onion_count)
    count.setToolTip(NAMES["onion_count_tip"])
    count.setPrefix(f"{NAMES['onion_count']} ")
    count.setEnabled(rig.on)
    count.valueChanged.connect(rig.set_onion_count)
    tool.toggled.connect(count.setEnabled)
    ml.addWidget(count)
    blast = QPushButton(NAMES["playblast"])
    blast.setObjectName("rig_playblast")
    blast.setToolTip(NAMES["playblast_tip"])
    blast.clicked.connect(lambda _=False: window.playblast())
    ml.addWidget(blast)
    ml.addStretch(1)
    panel.body_layout.addWidget(more)
    if rig.on and rig.name == name:
        _muscles(panel, rig)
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


def _muscles(panel: PropPanel, rig) -> None:
    """Muscle channels: pick a muscle of the joint picked last, set its activation and Key muscle; or let the
    motion work every muscle's effort out."""
    head = QLabel(NAMES["muscles"])
    head.setObjectName("faint")
    panel.body_layout.addWidget(head)
    row = QWidget()
    rl = QHBoxLayout(row)
    rl.setContentsMargins(0, 0, 0, 0)
    pick = QComboBox()
    pick.setObjectName("rig_muscle_pick")
    pick.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    pick.setMinimumContentsLength(6)
    pick.setToolTip(NAMES["muscle_pick_tip"])
    for m in rig.muscles():
        pick.addItem(m.replace("_", " "), m)
    rl.addWidget(pick, 1)
    key = QPushButton(NAMES["muscle_key"])
    key.setObjectName("rig_muscle_key")
    key.setToolTip(NAMES["muscle_key_tip"])
    key.setEnabled(pick.count() > 0)
    rl.addWidget(key)
    panel.body_layout.addWidget(row)
    vrow = QWidget()
    vl = QHBoxLayout(vrow)
    vl.setContentsMargins(0, 0, 0, 0)
    vl.addWidget(QLabel(NAMES["muscle_value"]))
    slider = QSlider(Qt.Horizontal)
    slider.setObjectName("rig_muscle_value")
    slider.setRange(0, 100)
    slider.setToolTip(NAMES["muscle_value_tip"])
    value = QLabel()
    value.setMinimumWidth(36)
    slider.valueChanged.connect(lambda v: value.setText(f"{v}%"))

    def show(_i: int = 0) -> None:
        slider.setValue(round(100 * rig.muscle_value(pick.currentData() or "")))
        value.setText(f"{slider.value()}%")

    pick.currentIndexChanged.connect(show)
    show()
    vl.addWidget(slider, 1)
    vl.addWidget(value)
    panel.body_layout.addWidget(vrow)
    key.clicked.connect(lambda _=False: rig.key_muscle(pick.currentData() or "", slider.value() / 100.0))
    motion = QPushButton(NAMES["from_motion"])
    motion.setObjectName("rig_from_motion")
    motion.setCheckable(True)
    motion.setChecked(rig.from_motion())
    motion.setToolTip(NAMES["from_motion_tip"])
    motion.toggled.connect(rig.set_from_motion)
    panel.body_layout.addWidget(motion)


def _library(panel: PropPanel, rig) -> None:
    """The body's pose library: pick a pose and Apply (keys it here) or Remove; type a name and Save pose."""
    head = QLabel(NAMES["library"])
    head.setObjectName("faint")
    panel.body_layout.addWidget(head)
    own = rig.poses()
    poses = [(p, None) for p in own] + rig.other_poses()  # (pose, the character whose library holds it)
    pick_row = QWidget()
    pl = QHBoxLayout(pick_row)
    pl.setContentsMargins(0, 0, 0, 0)
    pick = QComboBox()
    pick.setObjectName("rig_pose_pick")
    pick.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)  # long names never widen the Lens
    pick.setMinimumContentsLength(6)
    for label, source in poses:
        pick.addItem(label if source is None else f"{label} ({NAMES['from_body']} {source})", (label, source))
    pick.setPlaceholderText(NAMES["no_poses"])
    pick.setEnabled(bool(poses))
    pl.addWidget(pick, 1)

    def chosen():
        return pick.currentData() or (pick.currentText(), None)

    apply = QPushButton(NAMES["apply_pose"])
    apply.setObjectName("rig_apply_pose")
    apply.setToolTip(NAMES["apply_pose_tip"])
    apply.setEnabled(bool(poses))
    apply.clicked.connect(lambda _=False: rig.apply_pose(chosen()[0], rig.blend, chosen()[1]))
    pl.addWidget(apply)
    remove = QPushButton(NAMES["delete_pose"])
    remove.setObjectName("rig_delete_pose")
    remove.setToolTip(NAMES["delete_pose_tip"])
    remove.setEnabled(bool(own))
    remove.clicked.connect(lambda _=False: rig.delete_pose(chosen()[0]) if chosen()[1] is None else None)
    pick.currentIndexChanged.connect(lambda _i: remove.setEnabled(chosen()[1] is None and bool(own)))
    pl.addWidget(remove)
    panel.body_layout.addWidget(pick_row)
    blend_row = QWidget()
    bl = QHBoxLayout(blend_row)
    bl.setContentsMargins(0, 0, 0, 0)
    bl.addWidget(QLabel(NAMES["blend"]))
    slider = QSlider(Qt.Horizontal)
    slider.setObjectName("rig_blend")
    slider.setRange(0, 100)
    slider.setValue(round(100 * rig.blend))
    slider.setToolTip(NAMES["blend_tip"])
    value = QLabel(f"{slider.value()}%")
    value.setMinimumWidth(36)

    def blend(v: int) -> None:
        rig.blend = v / 100.0
        value.setText(f"{v}%")

    slider.valueChanged.connect(blend)
    bl.addWidget(slider, 1)
    bl.addWidget(value)
    panel.body_layout.addWidget(blend_row)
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
