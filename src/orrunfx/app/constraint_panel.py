# SPDX-License-Identifier: GPL-3.0-or-later
"""The sidebar's Constraints of an object, a camera or a lamp: what it aims at, travels along or trails behind, each with
Blender's settings (docs/CONSTRAINTS.md)."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QObject, Qt
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QToolButton, QVBoxLayout, QWidget

from ..anim import keys as K
from ..core import constraints as CN
from ..core.commands import CommandError
from ..scene.object_props import PropDef
from .attach_panel import MANY, _combo
from .lens_trays import PropRow
from .object_pick import common_joints, joint_word
from .widgets import PropPanel, icon_button

# setting: (label, what it does); numbers are in the units of core/constraints.py
WORDS = {
    **{f"use_{a}": (a.upper(), f"Take its {a.upper()}") for a in "xyz"},
    **{f"invert_{a}": (f"Invert {a.upper()}", "The other way round") for a in "xyz"},
    **{f"use_{m}_{a}": (f"{w} {a.upper()}", f"Limits it on this side of {a.upper()}") for a in "xyz" for m, w in (("min", "Minimum"), ("max", "Maximum"))},
    **{f"{m}_{a}": (f"{w} {a.upper()}", "In world space") for a in "xyz" for m, w in (("min", "Minimum"), ("max", "Maximum"))},
    "add_own": ("Offset", "Adds its own to what it copies"),
    "power": ("Power", "1 copies its scale, 2 squares it, -1 turns it round: smaller as the other one grows"),
    "use_min": ("Minimum", "Limits how small it gets"),
    "use_max": ("Maximum", "Limits how large it gets"),
    "least": ("Minimum Scale", "Never smaller than this: 1 is its own size"),
    "most": ("Maximum Scale", "Never larger than this: 1 is its own size"),
    "distance": ("Distance", "How far, in meters"),
    "clamp_region": ("Clamp Region", "Inside: no further than this. Outside: no nearer. On Surface: always this far"),
    "side": ("Min/Max", "The side of the target it stays on"),
    "gap": ("Offset", "How far from the target's level, in meters"),
    "influence": ("Influence", "How much of it counts: 0 none, 1 all"),
    "track_axis": ("Track Axis", "The side that points at the target"),
    "up_axis": ("Up Axis", "The side that stays upward"),
    "target_z": ("Target Z", "Up is the target's own Z, not the world's"),
    "lock_axis": ("Locked Axis", "It turns about this axis only, as a turret does"),
    "start_frame": ("Start Frame", "When it sets off"),
    "frames": ("Frames", "How many frames it takes"),
    "ease": ("Easing", "How it sets off and arrives"),
    "clamp": ("Clamp", "Stops at the end of the curve. Off: it starts again, round and round"),
    "offset": ("Offset", "Frames it goes later (or earlier, below 0)"),
    "fixed_position": ("Fixed Position", "Stays at Offset Factor on the curve; key that to move it by hand"),
    "offset_factor": ("Offset Factor", "Where on the curve: 0 its start, 1 its end"),
    "follow_curve": ("Follow Curve", "Turns with the curve"),
    "forward_axis": ("Forward Axis", "The side that goes first"),
    "curve_radius": ("Curve Radius", "Grows and shrinks with the curve's radius"),
    "place_offset": ("Side, Along, Up", "How far from the curve it is, in meters"),
    "damping": ("Damping", "0.05 swings for long, 1 doesn't swing"),
    "place": ("Location", "Its location trails"),
    "turn": ("Rotation", "Its rotation trails"),
    "moves": ("Joint", "How it moves on what it is attached to"),
    "value": ("Angle", "How far it has turned, in degrees"),
    "value_2": ("Twist", "How far it has turned about its line, in degrees"),
    "value_3": ("Swing", "How far it leans to the other side, in degrees"),
    "limited": ("Limits", "It goes no further than this"),
    "lower": ("Lower Limit", "The least"),
    "upper": ("Upper Limit", "The most"),
    "lower_2": ("Twist Lower Limit", "The least it turns, in degrees"),
    "upper_2": ("Twist Upper Limit", "The most it turns, in degrees"),
    "anchor": ("Joint At", "Where the joint is, in meters, as what it is attached to sees it"),
    "axis": ("Axis", "The line it turns about or slides along, as what it is attached to sees it"),
}
BLENDER = {"target_z": "use_target_z", "clamp": "Curve.use_path_clamp", "fixed_position": "use_fixed_location", "follow_curve": "use_curve_follow",
           "curve_radius": "use_curve_radius", "track_axis": "track_axis", "up_axis": "up_axis", "lock_axis": "lock_axis", "offset": "offset",
           "offset_factor": "offset_factor", "forward_axis": "forward_axis", "influence": "influence", "frames": "Curve.path_duration"}  # fmt: skip
MORE = {"copy_location": ("invert_x", "invert_y", "invert_z", "add_own"), "copy_rotation": ("invert_x", "invert_y", "invert_z", "add_own"),
        "follow_path": ("offset", "fixed_position", "offset_factor", "forward_axis", "up_axis", "curve_radius", "influence"),
        "track_to": ("target_z",), "joint": ("anchor", "axis", "influence")}  # fmt: skip
AXES = {"x": "X", "y": "Y", "z": "Z", "-x": "-X", "-y": "-Y", "-z": "-Z"}


def _prop(type_: str, key: str, moves: str = "") -> PropDef:
    metres = type_ == "joint" and moves in ("slider", "piston") and key in ("value", "lower", "upper")
    kind, default, lo, hi = {**CN.FIELDS[type_], **CN.COMMON}[key]
    word, tip = WORDS[key]
    if type_ == "lag" and key == "frames":
        tip = "How far behind it is: it has caught up after about this long"
    elif type_ == "spring" and key == "frames":
        tip = "How long one swing takes"
    if key in ("place_offset", "anchor", "axis"):
        return PropDef(key, word, "OBJECT", "Constraints", "vec3", list(default), "none", help=tip)
    if isinstance(kind, tuple):
        return PropDef(key, word, "OBJECT", "Constraints", "enum", default, BLENDER.get(key, "none"), options=kind, help=tip)
    if kind == "yes":
        return PropDef(key, word, "OBJECT", "Constraints", "bool", default, BLENDER.get(key, "none"), help=tip)
    fine = key in ("influence", "offset_factor", "damping", "power", "least", "most")
    if metres:
        word, tip, fine = {"value": ("Along", "How far along its line it is, in meters", True)}.get(key, (word, tip, True))
    elif type_ == "joint" and moves == "ball":
        word, tip = {"value": ("Twist", "How far it has turned about its axis, in degrees"), "value_2": ("Lean", "How far it leans to one side, in degrees"),
                     "upper_2": ("Lean, Most", "The most it leans, in degrees")}.get(key, (word, tip))  # fmt: skip
    return PropDef(key, word, "OBJECT", "Constraints", "float", default, BLENDER.get(key, "none"), help=tip, lo=lo, hi=hi, decimals=2 if fine else 1, step=0.05 if fine else 1.0)


def panel(win, key: str) -> PropPanel | None:
    """Constraints of an object; None for something that can have none."""
    try:
        got = win.engine.object_constraints(key)
    except CommandError:
        return None
    out = PropPanel("Constraints")
    out.setAccessibleName("Constraints")
    for i, c in enumerate(got["constraints"]):
        out.body_layout.addWidget(_one(win, key, c, i, len(got["constraints"])))
    add = QPushButton("Add Constraint")
    add.setToolTip("Copy, limit or aim its location and rotation, send it along a curve, or let it trail behind")
    add.clicked.connect(lambda: win.ops.popup(lambda m: win.ops.fill_constraints(m, [key])))
    out.body_layout.addWidget(add)
    return out


def _one(win, key: str, c: dict, i: int, many: int) -> QWidget:
    values = c["values"]
    send = lambda **kw: win._graph_edit("set_constraint", object=key, constraint=c["id"], **kw)  # noqa: E731

    def change(s: str, v) -> None:
        if v is None:
            v = CN.FIELDS[c["type"]].get(s, CN.COMMON.get(s, (0, None)))[1]
            v = list(v) if isinstance(v, tuple) else v
        send(values={s: v}, **({"frame": float(win.slider.value())} if s in c["keyed"] else {}))

    box = QWidget()
    box.setObjectName(f"constraint_{c['id']}")
    lay = QVBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 8)
    lay.setSpacing(4)
    head = QHBoxLayout()
    on = QCheckBox(c["label"])
    on.setChecked(not values["mute"])
    on.setToolTip("Off: it does nothing for now")
    on.clicked.connect(lambda yes: change("mute", not yes))
    head.addWidget(on, 1)
    if many > 1:
        up = _tool("↑", "Move it earlier: constraints work from the top down", lambda: send(index=i - 1))
        up.setEnabled(i > 0)
        head.addWidget(up)
    head.addWidget(_tool("×", "Remove it; it goes back to its own place", lambda: win._graph_edit("remove_constraint", object=key, constraint=c["id"])))
    lay.addLayout(head)
    if c["problem"]:
        bad = QLabel(c["problem"])
        bad.setObjectName("errorReason")
        bad.setWordWrap(True)
        lay.addWidget(bad)
    if "target" in values:
        lay.addLayout(_target(win, key, c, change))
        if "part" in values and values["target"]:
            lay.addLayout(_part(win, c, change))
    rest = MORE.get(c["type"], ())
    names = [s for s in CN.FIELDS[c["type"]] if s not in ("target", "part")] + ["influence"]
    shown = [s for s in dict.fromkeys(names) if s not in rest and s not in _idle(values)]
    for s in shown:
        lay.addWidget(_row(win, key, c, s, change))
    if rest:
        more = QWidget()
        ml = QVBoxLayout(more)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(4)
        for s in rest:
            ml.addWidget(_row(win, key, c, s, change))
        opened = win.__dict__.setdefault("_open_constraints", set())  # stays open while the sidebar is filled again
        b = QToolButton()
        b.setText("More")
        b.setCheckable(True)
        b.setChecked((key, c["id"]) in opened)
        b.setToolTip("Its other settings")
        b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        more.setVisible(b.isChecked())

        def show(yes: bool) -> None:
            b.setArrowType(Qt.ArrowType.DownArrow if yes else Qt.ArrowType.RightArrow)
            more.setVisible(yes)
            (opened.add if yes else opened.discard)((key, c["id"]))

        show(b.isChecked())
        b.toggled.connect(show)
        lay.addWidget(b)
        lay.addWidget(more)
    if c["type"] not in ("lag", "spring"):
        keep = QPushButton("Apply")
        keep.setToolTip("Remove it and leave the object where it is on this frame")
        keep.clicked.connect(lambda: win._graph_edit("remove_constraint", object=key, constraint=c["id"], keep=True, frame=float(win.slider.value())))
        lay.addWidget(keep)
    return box


def _idle(values: dict) -> set[str]:
    """The settings of a joint that say nothing for the way it moves."""
    if "use_min_x" in values:
        return {f"{m}_{a}" for a in "xyz" for m in ("min", "max") if not values[f"use_{m}_{a}"]}
    if "use_min" in values:
        return {w for w, on in (("least", "use_min"), ("most", "use_max")) if not values[on]}
    moves = values.get("moves")
    if moves is None:
        return set()
    out = {"hinge": {"value_2", "value_3", "lower_2", "upper_2"}, "slider": {"value_2", "value_3", "lower_2", "upper_2"},
           "piston": {"value_3"}, "ball": {"lower_2"}}[moves]  # fmt: skip
    return out | (set() if values["limited"] else {"lower", "upper", "lower_2", "upper_2"})


def _tool(text: str, tip: str, slot) -> QToolButton:
    b = QToolButton()
    b.setText(text)
    b.setToolTip(tip)
    b.setAccessibleName(tip)
    b.clicked.connect(lambda _=False: slot())
    return b


class _KeyIt(QObject):
    """The key button of a number that can be keyed, and the number at the frame on screen."""

    def __init__(self, win, key: str, c: dict, s: str, row: PropRow):
        super().__init__(row)
        self.win, self.key, self.s = win, key, s
        self.row: Any = row
        self.c = {**c["values"], "id": c["id"], "type": c["type"]}
        self.path = CN.channel(key, c["id"], s)
        self.button = icon_button("keyframe_hlt", "Key it at this frame")
        self.button.setAccessibleName(f"Key {row.p.label}")
        self.button.setCheckable(True)
        self.button.clicked.connect(self.press)
        self.row.layout().addWidget(self.button)
        self.show_frame()
        win.slider.valueChanged.connect(self.show_frame)

    def frame(self) -> float:
        return float(self.win.slider.value())

    def keys(self) -> list:
        ch = ((self.win.engine.scene.anim or {}).get("channels") or {}).get(self.path) or []
        return ch.get("keys", []) if isinstance(ch, dict) else ch

    def here(self) -> bool:
        return any(abs(K.frame(k) - self.frame()) < 1e-6 for k in self.keys())

    def show_frame(self, _frame: int = 0) -> None:
        on = self.here()
        self.button.setChecked(on)
        self.button.setToolTip("Delete the key at this frame" if on else "Key it at this frame")
        spin = self.row.editor
        if self.keys() and not spin.hasFocus():
            spin.setValue(self.now())

    def now(self) -> float:
        return self.win.engine._places(self.frame()).number(self.key, self.c, self.s)

    def press(self, _on: bool = False) -> None:
        if self.here():
            self.win._graph_edit("anim_delete_key", path=self.path, frame=self.frame())
        else:
            self.win._graph_edit("set_constraint", object=self.key, constraint=self.c["id"], values={self.s: self.row.editor.value()}, frame=self.frame())


def _row(win, key: str, c: dict, s: str, change) -> QWidget:
    p, v = _prop(c["type"], s, c["values"].get("moves", "")), c["values"][s]
    if s in c["keyed"]:
        v = win.engine._places(float(win.slider.value())).number(key, {**c["values"], "id": c["id"], "type": c["type"]}, s)

    def edited(s: str, new) -> None:
        if new is not None and s in c["keyed"] and abs(new - row.key_it.now()) < 0.51 * 10.0 ** -p.decimals:
            return  # clicked into and left as it was at this frame: nothing to key
        change(s, new)

    row: Any = PropRow(p, v, v != p.default, key, edited)
    if p.kind == "enum" and set(p.options) <= set(AXES):
        for i, o in enumerate(p.options):
            row.editor.setItemText(i, AXES[o])
    row.editor.setAccessibleName(p.label)
    if s in CN.KEYED:
        row.key_it = _KeyIt(win, key, c, s, row)
    return row


def _line(word: str, tip: str, w: QWidget) -> QHBoxLayout:
    line = QHBoxLayout()
    line.setContentsMargins(8, 0, 0, 0)
    line.setSpacing(8)
    lab = QLabel(word)
    lab.setMinimumWidth(88)
    lab.setToolTip(tip)
    w.setAccessibleName(word)
    w.setToolTip(tip)
    line.addWidget(lab)
    line.addWidget(w, 1)
    return line


def _target(win, key: str, c: dict, change) -> QHBoxLayout:
    now = c["values"]["target"]
    box = _combo()
    names = win.ops.curves([key]) if c["type"] == "follow_path" else win.ops.targets([key])[:MANY]
    for k in dict.fromkeys([*([now] if now else []), *names]):
        box.addItem(win.ops._word(k), k)
    box.setCurrentIndex(box.findData(now))
    box.activated.connect(lambda _i: change("target", box.currentData()) if box.currentData() != now else None)
    return _line("Target", "The curve it goes along" if c["type"] == "follow_path" else "What it points at" if c["type"] in CN.TRACKS else "The object it goes by", box)


def _part(win, c: dict, change) -> QHBoxLayout:
    now = c["values"]["part"]
    joints = win.ops.joints(c["values"]["target"])
    if joints:
        box = _combo()
        box.addItem("Whole Character", "")
        near = common_joints(joints)
        for j in dict.fromkeys([*([now] if now else []), *near, *joints]):
            box.addItem(joint_word(j), j)
        box.setCurrentIndex(max(0, box.findData(now)))
        box.activated.connect(lambda _i: change("part", box.currentData()) if box.currentData() != now else None)
        return _line("Part", "The part of the body it points at", box)
    text = QLineEdit(now)
    text.setPlaceholderText("Leave blank for all, or numbers: 12, 40, 77")
    text.editingFinished.connect(lambda: change("part", text.text().strip()) if text.text().strip() != now else None)
    return _line("Points", "1 or 3 points of its mesh, by number. Empty: its middle", text)


__all__ = ["panel"]
