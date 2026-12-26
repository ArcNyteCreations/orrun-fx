# SPDX-License-Identifier: GPL-3.0-or-later
"""The Pose section of the Lens (A6, A7): shown while a character is selected.

The Pose tool toggle (controls on the body), Key pose, Rest pose, Mirror and Flip; Whole body and Fill in-betweens (how a
drag and a key behave); the In-between slider, filling, baking and holding a joint; the Physics ghost with what it says
at this frame and Accept; Onion skins (how many keys each side) and Live flesh; Playblast; the muscles of the joint picked last (key an activation by hand, effort from
the motion); motion capture (read a BVH file, map its limbs onto this body, import keys); the body's pose library (save, apply with a blend slider, remove; other bodies' poses cross over); and the joints nearest their limits, each with its cause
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

from .names import RIG as NAMES
from .widgets import PropPanel

FOLLOW = "follow"  # orrunfx.character.core.rig.follow.FOLLOW: a limb that swings after the body


def fill(window, name: str, obj: dict) -> None:
    """Add the Pose section for ``name`` if it is a character (one call from MainWindow._fill_props)."""
    if obj.get("kind") != "character":
        return
    rig = window.rig
    panel = PropPanel("Pose")
    top, second = _row(panel), _row(panel)  # the Lens is narrow: a third button on the first row cut words short
    tool = QPushButton(NAMES["tool"])
    tool.setCheckable(True)
    tool.setChecked(rig.on)
    tool.setToolTip(NAMES["tool_tip"])
    tool.toggled.connect(rig.set_on)
    top.addWidget(tool)
    for key, act, into in (("key", rig.key, top), ("reset", rig.reset, second), ("mirror", rig.mirror, second),
                           ("flip", rig.flip, second)):  # fmt: skip
        b = QPushButton(NAMES[key])
        b.setObjectName(f"rig_{key}")
        b.setToolTip(NAMES[f"{key}_tip"])
        b.setEnabled(rig.on)
        b.clicked.connect(lambda _=False, act=act: act())
        tool.toggled.connect(b.setEnabled)
        into.addWidget(b)
    top.addStretch(1)
    second.addStretch(1)
    _body(panel, rig, tool)
    looks, more = _row(panel), _row(panel)  # onion skins and live flesh; how many onion keys
    for key, state, act in (("onion", rig.onion, rig.set_onion), ("flesh", rig.flesh_on, rig.set_flesh)):
        b = QPushButton(NAMES[key])
        b.setObjectName(f"rig_{key}")
        b.setCheckable(True)
        b.setChecked(state)
        b.setToolTip(NAMES[f"{key}_tip"])
        b.setEnabled(rig.on)
        b.toggled.connect(act)
        tool.toggled.connect(b.setEnabled)
        looks.addWidget(b)
    count = QSpinBox()
    count.setObjectName("rig_onion_count")
    count.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)  # with buttons the number gets no room in this style
    count.setMinimumWidth(48)
    count.setRange(1, 3)
    count.setValue(rig.onion_count)
    count.setToolTip(NAMES["onion_count_tip"])
    count.setEnabled(rig.on)
    count.valueChanged.connect(rig.set_onion_count)
    tool.toggled.connect(count.setEnabled)
    said = QLabel(NAMES["onion_count"])
    said.setToolTip(NAMES["onion_count_tip"])
    more.addWidget(said)
    more.addWidget(count)
    blast = QPushButton(NAMES["playblast"])
    blast.setObjectName("rig_playblast")
    blast.setToolTip(NAMES["playblast_tip"])
    blast.clicked.connect(lambda _=False: window.playblast())
    looks.addStretch(1)
    more.addStretch(1)
    last = _row(panel)
    last.addWidget(blast)
    last.addStretch(1)
    if rig.on and rig.name == name:
        _between(panel, rig)
        _ghost(panel, rig)
    _motion(panel, rig, name)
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


def _row(panel: PropPanel) -> QHBoxLayout:
    row = QWidget()
    lay = QHBoxLayout(row)
    lay.setContentsMargins(0, 0, 0, 0)
    panel.body_layout.addWidget(row)
    return lay


def _button(key: str, act, on: bool | None = None) -> QPushButton:
    """A button named in names.py: a toggle when ``on`` is given."""
    b = QPushButton(NAMES[key])
    b.setObjectName(f"rig_{key}")
    b.setToolTip(NAMES[f"{key}_tip"])
    if on is None:
        b.clicked.connect(lambda _=False: act())
    else:
        b.setCheckable(True)
        b.setChecked(on)
        b.toggled.connect(act)
    return b


def _body(panel: PropPanel, rig, tool: QPushButton) -> None:
    """How a drag behaves: the whole body or one limb, and whether keying fills the frames round the key."""
    for b in (_button("whole", rig.set_whole, rig.whole), _button("live", rig.set_live, rig.live)):
        b.setEnabled(rig.on)
        tool.toggled.connect(b.setEnabled)
        lay = _row(panel)
        lay.addWidget(b)
        lay.addStretch(1)


def _between(panel: PropPanel, rig) -> None:
    """The In-between slider (drag to see, let go to key), filling and baking, and what the picked joint does here."""
    head = QLabel(NAMES["tween"])
    head.setObjectName("faint")
    panel.body_layout.addWidget(head)
    lay = _row(panel)
    mode = QComboBox()
    mode.setObjectName("rig_tween_mode")
    mode.setToolTip(NAMES["tween_mode_tip"])
    mode.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    mode.setMinimumContentsLength(8)
    for key, label in NAMES["tween_modes"].items():
        mode.addItem(label, key)
    mode.setCurrentIndex(max(0, mode.findData(rig.tween_mode)))
    lay.addWidget(mode, 1)
    lay = _row(panel)
    rig.tweening = False  # a slider held while the card is built anew never says it was let go
    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setObjectName("rig_tween")
    slider.setToolTip(NAMES["tween_tip"])
    value = QLabel()
    value.setMinimumWidth(40)

    def ranged(_i: int = 0) -> None:
        rig.tween_mode = mode.currentData()
        between = rig.tween_mode in ("tween", "ease")
        slider.blockSignals(True)
        slider.setRange(-25 if between else -100 if rig.tween_mode == "push_pull" else 0, 125 if between else 100)
        slider.setValue(50 if between else 0)
        slider.blockSignals(False)
        value.setText(f"{slider.value()}%")

    def moved(v: int) -> None:
        value.setText(f"{v}%")
        why = rig.show_tween(v / 100.0)
        if not why and not slider.isSliderDown():  # an arrow key or a click on the track: one step, keyed at once
            rig.key_tween(v / 100.0)

    mode.currentIndexChanged.connect(ranged)
    ranged()
    slider.valueChanged.connect(moved)
    slider.sliderReleased.connect(lambda: rig.key_tween(slider.value() / 100.0))
    lay.addWidget(slider, 1)
    lay.addWidget(value)
    lay = _row(panel)
    for b in (_button("fill_all", lambda: rig.fill_all(True)), _button("unfill", lambda: rig.fill_all(False)),
              _button("bake", rig.bake)):  # fmt: skip
        lay.addWidget(b)
    lay.addStretch(1)
    lay = _row(panel)
    joint = rig.picked()
    from .rig_controls import nice

    lab = QLabel(nice(joint) if joint else NAMES["hold"])
    lab.setToolTip(NAMES["hold_tip"])
    lay.addWidget(lab)
    hold = QComboBox()
    hold.setObjectName("rig_hold")
    hold.setToolTip(NAMES["hold_tip"])
    for key, label in NAMES["hold_states"].items():
        hold.addItem(label, key)
    hold.setCurrentIndex(max(0, hold.findData(rig.hold_state())))
    hold.setEnabled(joint is not None)
    hold.activated.connect(lambda _i: rig.set_hold(hold.currentData()))
    lay.addWidget(hold, 1)
    lay.addWidget(_button("unpin", rig.clear_pins))


def _ghost(panel: PropPanel, rig) -> None:
    """The physics ghost: show it, read what it says here, accept it onto a layer as strongly as you like."""
    lay = _row(panel)
    lay.addWidget(_button("ghost", rig.set_ghost, rig.ghost_on))
    accept = _button("ghost_accept", rig.accept_ghost)
    drop = _button("ghost_drop", rig.drop_ghost)
    lay.addStretch(1)
    lay = _row(panel)
    lay.addWidget(accept)
    lay.addWidget(drop)
    lay.addStretch(1)
    lay = _row(panel)
    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setObjectName("rig_ghost_weight")
    slider.setRange(0, 100)
    slider.setValue(round(100 * rig.ghost_weight))
    slider.setToolTip(NAMES["ghost_weight_tip"])
    value = QLabel(f"{slider.value()}%")
    value.setMinimumWidth(40)

    def weigh(v: int) -> None:
        rig.ghost_weight = v / 100.0
        value.setText(f"{v}%")

    slider.valueChanged.connect(weigh)
    lay.addWidget(slider, 1)
    lay.addWidget(value)
    says = QLabel()
    says.setObjectName("rig_ghost_says")
    says.setWordWrap(True)
    panel.body_layout.addWidget(says)

    def show() -> None:
        says.setText(rig.ghost_text())
        says.setVisible(bool(says.text()))
        off = rig.ghost_on and not rig.ghost_note and any(x["state"] == "off" for x in rig.ghost_spans())
        accept.setEnabled(off)
        drop.setEnabled(rig.ghost_layer() is not None)

    rig.show_ghost_state = show
    says.destroyed.connect(lambda: setattr(rig, "show_ghost_state", None) if rig.show_ghost_state is show else None)
    show()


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


def _limb_label(key: str) -> str:
    """'leg.L.1' -> 'Leg L 2' (pairs counted from the back, from 1); 'tail.0' -> 'Tail 1'."""
    parts = key.split(".")
    if len(parts) == 2:
        return f"{parts[0].capitalize()} {int(parts[1]) + 1}"
    kind, side, k = parts
    return f"{kind.capitalize()} {side} {int(k) + 1}"


def _motion(panel: PropPanel, rig, name: str) -> None:
    """Motion capture (A8): read a BVH, FBX, glTF or USD file, edit which of its limbs each of this body's limbs follows (and
    how far behind in the step cycle; an arm or wing may follow through instead), set how loosely tails and such
    limbs swing after the body, then Import keys from the playhead."""
    head = QLabel(NAMES["motion"])
    head.setObjectName("faint")
    panel.body_layout.addWidget(head)
    m = rig.motion_for(name)
    top = QWidget()
    tl = QHBoxLayout(top)
    tl.setContentsMargins(0, 0, 0, 0)
    pick = QPushButton(NAMES["motion_pick"])
    pick.setObjectName("rig_motion_pick")
    pick.setToolTip(NAMES["motion_pick_tip"])
    pick.clicked.connect(lambda _=False: rig.pick_motion(name))
    tl.addWidget(pick)
    auto = QPushButton(NAMES["motion_auto"])
    auto.setObjectName("rig_motion_auto")
    auto.setToolTip(NAMES["motion_auto_tip"])
    auto.setEnabled(m is not None)
    auto.clicked.connect(lambda _=False: rig.auto_map())
    tl.addWidget(auto)
    tl.addStretch(1)
    panel.body_layout.addWidget(top)
    if m is None:
        note = QLabel(NAMES["motion_none"])
        note.setObjectName("faint")
        panel.body_layout.addWidget(note)
        return
    from pathlib import Path

    about = QLabel(f"{Path(m['path']).name} · {m['seconds']:.2f} s · {m['frames']} frames")
    about.setObjectName("rig_motion_about")
    about.setWordWrap(True)
    panel.body_layout.addWidget(about)
    if len(m.get("skeletons") or []) > 1:  # a USD file with several animated skeletons: which one to read
        srow = QWidget()
        sl = QHBoxLayout(srow)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.addWidget(QLabel(NAMES["motion_skeleton"]))
        skel = QComboBox()
        skel.setObjectName("rig_motion_skeleton")
        skel.setToolTip(NAMES["motion_skeleton_tip"])
        skel.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        skel.setMinimumContentsLength(6)
        for sk in m["skeletons"]:
            skel.addItem(sk.rsplit("/", 1)[-1] or sk, sk)
        skel.setCurrentIndex(max(0, skel.findData(m.get("skeleton"))))
        skel.currentIndexChanged.connect(lambda _i, c=skel: rig.pick_motion(name, m["path"], prim=c.currentData()))
        sl.addWidget(skel, 1)
        panel.body_layout.addWidget(srow)
    sources = {k: [s["key"] for s in m["source"] if s["kind"] == k] for k in ("leg", "arm")}  # a leg follows a leg
    for t in m["target"]:
        row = QWidget()
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)
        label = QLabel(_limb_label(t["key"]))
        label.setToolTip(" > ".join(t["joints"]))
        label.setMinimumWidth(48)
        rl.addWidget(label)
        combo = QComboBox()
        combo.setObjectName(f"rig_motion_map_{t['key']}")
        combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(4)
        combo.setToolTip(f"{_limb_label(t['key'])} {NAMES['motion_follows']} this limb of the file")
        combo.addItem(NAMES["motion_nothing"], "")
        for s in sources[t["kind"]]:
            combo.addItem(_limb_label(s), s)
        if t["kind"] == "arm":  # an arm or a wing may swing after the body instead (a leg carries it)
            combo.addItem(NAMES["motion_follow"], FOLLOW)
        now = m["mapping"].get(t["key"])
        combo.setCurrentIndex(max(0, combo.findData(now[0])) if now else 0)
        rl.addWidget(combo, 1)
        phase = QSpinBox()
        phase.setObjectName(f"rig_motion_phase_{t['key']}")
        phase.setRange(0, 95)
        phase.setSingleStep(5)
        phase.setSuffix("%")
        phase.setToolTip(NAMES["motion_phase_tip"])
        phase.setValue(round(100 * now[1]) if now else 0)
        phase.setMaximumWidth(64)
        phase.setEnabled(now is not None and now[0] != FOLLOW)
        combo.currentIndexChanged.connect(
            lambda _i, c=combo, p=phase, k=t["key"]: (rig.map_limb(k, c.currentData() or None, p.value() / 100.0),
                                                     p.setEnabled(c.currentData() not in ("", None, FOLLOW))))  # fmt: skip
        phase.valueChanged.connect(
            lambda v, c=combo, k=t["key"]: rig.map_limb(k, c.currentData() or None, v / 100.0) if c.currentData() else None)
        rl.addWidget(phase)
        panel.body_layout.addWidget(row)
    for tail in m.get("tails") or []:  # always swing after the body (no limb of the file drives them)
        trow = QLabel(f"{_limb_label(tail['key'])}: {NAMES['motion_tails'].lower()}")
        trow.setObjectName(f"rig_motion_tail_{tail['key']}")
        trow.setToolTip(" > ".join(tail["joints"]))
        panel.body_layout.addWidget(trow)
    frow = QWidget()
    fl = QHBoxLayout(frow)
    fl.setContentsMargins(0, 0, 0, 0)
    flabel = QLabel(NAMES["motion_follow_short"])
    flabel.setToolTip(NAMES["motion_follow_tip"])
    fl.addWidget(flabel)
    follow = QSlider(Qt.Orientation.Horizontal)
    follow.setObjectName("rig_motion_follow")
    follow.setRange(0, 100)
    follow.setValue(round(100 * float(m.get("follow", 0.5))))
    follow.setToolTip(NAMES["motion_follow_tip"])
    fl.addWidget(follow, 1)
    fval = QLabel(f"{follow.value()}%")
    fval.setMinimumWidth(34)
    follow.valueChanged.connect(lambda v, lab=fval: (lab.setText(f"{v}%"), rig.set_follow(v / 100.0)))
    fl.addWidget(fval)
    panel.body_layout.addWidget(frow)
    go = QWidget()
    gl = QHBoxLayout(go)
    gl.setContentsMargins(0, 0, 0, 0)
    every = QSpinBox()
    every.setObjectName("rig_motion_every")
    every.setRange(1, 12)
    every.setValue(1)
    every.setPrefix(f"{NAMES['motion_every']} ")
    every.setToolTip(NAMES["motion_every_tip"])
    gl.addWidget(every)
    run = QPushButton(NAMES["motion_import"])
    run.setObjectName("rig_motion_import")
    run.setToolTip(NAMES["motion_import_tip"])
    run.clicked.connect(lambda _=False: rig.import_motion(every.value()))
    gl.addWidget(run)
    gl.addStretch(1)
    panel.body_layout.addWidget(go)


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
