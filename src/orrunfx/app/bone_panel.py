# SPDX-License-Identifier: GPL-3.0-or-later
"""The Pose page's constraints on the picked bone (docs/POSING.md, "Bone constraints"): each with Blender's settings, the usual ones in
sight and the rest under More."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QObject, Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QLineEdit, QMenu, QPushButton, QToolButton, QVBoxLayout, QWidget

from ..character import constraints as CO
from ..character import controls as CT
from ..character.bone_curves import MOST, line_through
from ..core.params import choice_name
from ..rig import bendy as BB
from ..rig import bone_constraints as BC
from .widgets import icon_button
from .widgets import RealSpinBox

# as Blender's own menu has them, with what each is for
MENU = {
    "Transform": {
        "copy_location": "Be where something else is", "copy_rotation": "Turn as something else does", "copy_scale": "Be as big as something else",
        "copy_transforms": "Copy place, turn and size", "limit_distance": "Stay within a distance of something", "limit_location": "Stay inside a box",
        "limit_rotation": "Turn only so far", "limit_scale": "Grow and shrink only so far", "maintain_volume": "Get thinner when it gets longer",
        "transformation": "Turn something else's move into a turn, or the other way round"},
    "Tracking": {
        "ik": "The bones above bend so that it reaches something", "spline_ik": "A chain of bones lies along a curve",
        "damped_track": "Point at something, the shortest way", "locked_track": "Point at something, turning about one axis only",
        "track_to": "Point at something and stay upright", "stretch_to": "Stretch until it touches something", "clamp_to": "Slide along a curve"},
    "Relationship": {
        "child_of": "Hang on something else, as much as you like", "armature": "Hang on several bones at once", "floor": "Don't go through something",
        "follow_path": "Travel along a curve", "pivot": "Turn about another point", "shrinkwrap": "Stay on a surface",
        "action": "Go into a saved pose as something moves"},
}  # fmt: skip
WORDS = {
    "influence": ("Influence", "How much of it counts: 0 none, 1 all"), "head_tail": ("Head/Tail", "Where along the target bone: 0 its start, 1 its end"),
    "chain": ("Chain Length", "How many bones bend, this one included. 0: all of them up to the hips"),
    "tail": ("Use Tail", "Its far end gets there. Off: its start does"), "pole": ("Pole Target", "What the elbow or knee points at"),
    "target_space": ("Target Space", "Which axes the target is read in"), "owner_space": ("Owner Space", "Which axes this bone is moved in"),
    "space_target": ("Custom Space", "The object or bone whose axes 'Custom' means"), "mix": ("Mix", "How it goes together with the pose the bone has"),
    "along": ("Side", ""), "turn": ("Rotation", "The last bone also faces as the target does"), "min": ("Minimum", "Nothing below this"),
    "max": ("Maximum", "Nothing above this"), "map_from": ("Map From", "What of the target counts"), "map_to": ("Map To", "What of the bone changes"),
    "from_min": ("From Min", "The target at the start"), "from_max": ("From Max", "The target at the end"), "to_min": ("To Min", "This bone at the start"),
    "to_max": ("To Max", "This bone at the end"), "motion": ("Action", "The pose it goes into (saved with Save Pose)"), "start": ("Start", "0 is rest, 100 the saved pose"),
    "end": ("End", "0 is rest, 100 the saved pose"), "how": ("Wrap Method", "How it finds the surface"), "gap": ("Gap", "How far above it stays, in meters"),
    "distance": ("Distance", "In meters"), "rest_length": ("Rest Length", "In meters. 0: the bone's own length"), "axes": ("Axes", "The axes it works on"),
    "invert": ("Invert", "These axes the other way"), "location": ("Location", "The axes it goes along with"), "rotation": ("Rotation", "The turns it goes along with"),
    "scale": ("Scale", "The sizes it goes along with"), "offset_factor": ("Offset Factor", "0 its start, 1 its end; key it to travel"),
    "time": ("Evaluation Time", "How far into the pose, 0 to 1, instead of from a target; it can be keyed"), "inverse": ("Inverse Correction", ""), "even": ("Even Divisions", "Each bone the same length along the curve"),
}  # fmt: skip
MAIN = {  # the settings in sight; the rest are under More
    "copy_location": ("axes",), "copy_rotation": ("axes",), "copy_scale": ("axes",), "copy_transforms": ("mix",), "limit_distance": ("distance", "limit"),
    "limit_location": ("min", "max", "owner_space"), "limit_rotation": ("min", "max", "owner_space"), "limit_scale": ("min", "max"),
    "maintain_volume": ("free_axis", "volume"), "transformation": ("map_from", "from_min", "from_max", "map_to", "to_min", "to_max"),
    "ik": ("chain", "pole", "stretch"), "spline_ik": ("chain", "even"), "damped_track": ("track_axis",), "locked_track": ("track_axis", "lock_axis"),
    "track_to": ("track_axis", "up_axis"), "stretch_to": ("rest_length", "volume"), "clamp_to": ("main_axis",), "child_of": ("inverse",),
    "armature": ("targets",), "floor": ("side", "gap"), "follow_path": ("offset_factor", "follow_curve"), "pivot": ("offset", "when"),
    "shrinkwrap": ("how", "distance"), "action": ("motion", "channel", "min", "max"),
}  # fmt: skip
SPACE_WORDS = {"world": "World Space", "custom": "Custom Space", "pose": "Pose Space", "local_with_parent": "Local with Parent", "local": "Local Space", "local_owner": "Local Space (Owner Orientation)"}
PAIRS = {"bone": "target", "pole_bone": "pole", "space_bone": "space_target"}  # shown in one row with the object they are on


def word(s: str) -> str:
    return WORDS[s][0] if s in WORDS else choice_name(s)


def said(option: str) -> str:
    if option.lstrip("-") in ("x", "y", "z"):
        return option.upper()
    return SPACE_WORDS.get(option) or (option if option.isupper() else choice_name(option))


def fill_add(win, m: QMenu, joint: str) -> None:
    """Rows that put a constraint on ``joint``, sorted as in MENU."""
    m.clear()
    m.setToolTipsVisible(True)
    name = win.rig.name
    for group, kinds in MENU.items():
        sub = m.addMenu(group)
        sub.setToolTipsVisible(True)
        for t, tip in kinds.items():
            sub.addAction(BC.LABELS[t], lambda t=t: win._graph_edit("add_bone_constraint", name=name, joint=joint, type=t, frame=float(win.slider.value()))).setToolTip(tip)


def section(win, joint: str, lay: QVBoxLayout) -> None:
    """The constraints on ``joint`` of the posed character, and the button that adds one."""
    name = win.rig.name
    rows = win.engine.bone_constraints(name, joint)["constraints"]
    for i, c in enumerate(rows):
        lay.addWidget(_One(win, name, c, i, len(rows)))
    add = QPushButton("Add Constraint")
    add.setObjectName("rig_constrain")
    add.setAccessibleName("Add Constraint")
    add.setToolTip(f"Let the {CT.label(joint).lower()} follow, point at, or stay within something, on top of its keys")
    menu = QMenu(add)
    fill_add(win, menu, joint)
    add.setMenu(menu)
    row = QHBoxLayout()
    row.addWidget(add)
    row.addStretch(1)
    lay.addLayout(row)


def _tool(text: str, tip: str, slot) -> QToolButton:
    b = QToolButton()
    b.setText(text)
    b.setToolTip(tip)
    b.setAccessibleName(tip)
    b.clicked.connect(lambda _=False: slot())
    return b


class _One(QWidget):
    def __init__(self, win, name: str, c: dict, i: int, many: int):
        super().__init__()
        self.win, self.name, self.c, self.v = win, name, c, c["values"]
        self.setObjectName(f"bone_{c['id']}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 8)
        lay.setSpacing(4)
        head = QHBoxLayout()
        on = QCheckBox(c["label"])
        on.setObjectName(f"bone_{c['id']}_on")
        on.setChecked(not self.v["mute"])
        on.setToolTip("Off: it does nothing for now")
        on.clicked.connect(lambda yes: self.set(mute=not yes))
        head.addWidget(on, 1)
        if many > 1:
            up = _tool("↑", "Moves this modifier earlier in the stack", lambda: self.send(index=i - 1))
            up.setEnabled(i > 0)
            head.addWidget(up)
        head.addWidget(_tool("×", "Remove it; the bone goes back to its keys", self.remove))
        lay.addLayout(head)
        if c["problem"]:
            bad = QLabel(c["problem"])
            bad.setObjectName("errorReason")
            bad.setWordWrap(True)
            lay.addWidget(bad)
        fields = [s for s in BC.FIELDS[c["type"]] if s not in ("target", *PAIRS)]
        if "target" in BC.FIELDS[c["type"]]:
            lay.addLayout(self.row("target"))
        main = [s for s in MAIN[c["type"]] if s in fields]
        for s in (*main, "influence"):
            lay.addLayout(self.row(s))
        rest = [s for s in fields if s not in main]
        if "custom" in (self.v.get("target_space"), self.v.get("owner_space")):
            rest.append("space_target")
        opened = win.__dict__.setdefault("_open_bone_constraints", set())  # stays open while the page is built again
        more, b = QWidget(), QToolButton()
        ml = QVBoxLayout(more)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(4)
        for s in rest:
            ml.addLayout(self.row(s))
        keep = QPushButton("Apply")
        keep.setToolTip("Key the pose it makes at this frame, and remove it")
        keep.setAccessibleName(f"Apply {c['label']}")
        keep.clicked.connect(lambda: win._graph_edit("remove_bone_constraint", name=name, constraint=c["id"], keep=True, frame=self.frame()))
        ml.addWidget(keep)
        b.setText("More")
        b.setCheckable(True)
        b.setChecked(c["id"] in opened)
        b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        b.setToolTip("Its other settings")

        def show(yes: bool) -> None:
            b.setArrowType(Qt.ArrowType.DownArrow if yes else Qt.ArrowType.RightArrow)
            more.setVisible(yes)
            (opened.add if yes else opened.discard)(c["id"])

        lay.addWidget(b)
        lay.addWidget(more)
        show(b.isChecked())
        b.toggled.connect(show)

    # -- sending ----------------------------------------------------------------------------------------------------------------
    def frame(self) -> float:
        return float(self.win.slider.value())

    def send(self, **kw) -> None:
        self.win._graph_edit("set_bone_constraint", name=self.name, constraint=self.c["id"], **kw)

    def set(self, **values) -> None:
        if any(self.v.get(k) != v for k, v in values.items()):
            self.send(values=values, **({"frame": self.frame()} if set(values) & set(self.c["keyed"]) else {}))

    def remove(self) -> None:
        self.win._graph_edit("remove_bone_constraint", name=self.name, constraint=self.c["id"])

    # -- rows -------------------------------------------------------------------------------------------------------------------
    def row(self, s: str) -> QHBoxLayout:
        label, tip = word(s), WORDS.get(s, ("", ""))[1]
        if s == "target":
            curve = self.c["type"] in ("clamp_to", "follow_path", "spline_ik")
            label, tip = ("Curve", "The curve it goes along") if curve else ("Surface", "The mesh it stays on") if self.c["type"] == "shrinkwrap" else ("Target", "What it looks at")
        line = QHBoxLayout()
        line.setContentsMargins(8, 0, 0, 0)
        line.setSpacing(8)
        lab = QLabel(label)
        lab.setMinimumWidth(84)
        lab.setToolTip(tip or label)
        line.addWidget(lab)
        for w in self.editors(s):
            w.setObjectName(w.objectName() or f"bone_{self.c['id']}_{s}")
            w.setAccessibleName(w.accessibleName() or label)
            w.setToolTip(w.toolTip() or tip or label)
            line.addWidget(w, 1 if isinstance(w, QComboBox | QDoubleSpinBox) else 0)
        if s in BC.KEYED and not (s == "time" and self.v[s] is None):
            line.addWidget(_Key(self, s).button)
        elif not isinstance(line.itemAt(line.count() - 1).widget(), QComboBox | QDoubleSpinBox):  # ty: ignore[missing-union-attribute]
            line.addStretch(1)
        return line

    def editors(self, s: str) -> list[QWidget]:
        kind, _default, lo, hi = (*{**BC.COMMON, **BC.FIELDS[self.c["type"]]}[s], 0, 0)[:4]
        v: Any = self.v[s]
        if s in ("target", "pole", "space_target"):
            return self.targets(s)
        if s == "motion":
            return [self.combo([("", "Choose a pose"), *((p, p) for p in self.win.rig.poses())], v, lambda x: self.set(motion=x))]
        if isinstance(kind, tuple):
            return [self.combo([(o, said(o)) for o in kind], v, lambda x: self.set(**{s: x}))]
        if kind == "yes":
            return [self.check("", v, lambda x: self.set(**{s: x}))]
        if kind in ("number", "count"):
            return [self.number(self.now(s), lo, hi, lambda x: self.set(**{s: x}), 0 if kind == "count" else 3 if hi > 1e5 else 2)]
        if kind == "maybe":
            box = self.number(1.0 if v is None else self.now(s), lo, hi, lambda x: self.set(**{s: x}), 2)
            box.setEnabled(v is not None)
            return [self.check("", v is not None, lambda x: self.set(**{s: min(max(1.0, lo), hi) if x else None})), box]
        if kind == "axes":
            return [self.check(a.upper(), a in v, lambda x, a=a: self.set(**{s: "".join(k for k in "xyz" if (x if k == a else k in v))}), f"{word(s)} {a.upper()}") for a in "xyz"]
        if kind == "axes3":
            return [self.combo([(a, a.upper()) for a in "xyz"], v[i], lambda x, i=i: self.set(**{s: v[:i] + x + v[i + 1 :]}), f"{word(s)} for {'XYZ'[i]}") for i in range(3)]
        if kind == "numbers":
            return [self.number(v[i], lo or -1e6, hi or 1e6, lambda x, i=i: self.set(**{s: [*v[:i], x, *v[i + 1 :]]}), 2, f"{word(s)} {'XYZ'[i]}") for i in range(3)]
        if kind == "limits":
            return self.limits(s, v or [None] * 3)
        if kind == "matrix":
            here = QPushButton("Add Spline IK Chain")
            here.setToolTip("From this frame's place of both: it stays where it is now, and goes along from here on (Blender: Set Inverse)")
            here.clicked.connect(lambda: self.win._graph_edit("set_bone_constraint", name=self.name, constraint=self.c["id"], fit=True, frame=self.frame()))
            clear = QPushButton("Clear")
            clear.setToolTip("Sit right on the target (Blender: Clear Inverse)")
            clear.clicked.connect(lambda: self.set(inverse=None))
            return [here, clear]
        if kind == "targets":
            return self.several(v or [])
        t = QLineEdit(str(v))
        t.editingFinished.connect(lambda: self.set(**{s: t.text()}))
        return [t]

    def now(self, s: str) -> float:
        """A number as its keys have it at the frame on screen."""
        c = self.win.engine.scene.find(self.name)
        p = CO.channel(self.c["id"], s)
        if c is None or p not in c.channels:
            return float(self.v[s])
        from ..anim.curve import value_at

        return float(value_at(c.channels[p], self.frame() * float(c.fps) / float(self.win.engine.scene.settings.fps)))

    def combo(self, options, now, run, name: str = "") -> QComboBox:
        box = QComboBox()
        box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        box.setMinimumContentsLength(4)
        for k, w in options:
            box.addItem(w, k)
        if box.findData(now) < 0:
            box.addItem(str(now), now)
        box.setCurrentIndex(box.findData(now))
        box.setAccessibleName(name)
        box.activated.connect(lambda _i: run(box.currentData()))
        return box

    def check(self, text: str, on: bool, run, name: str = "") -> QCheckBox:
        b = QCheckBox(text)
        b.setChecked(bool(on))
        b.setAccessibleName(name)
        b.clicked.connect(lambda x: run(bool(x)))
        return b

    def number(self, v: float, lo: float, hi: float, run, decimals: int = 2, name: str = "") -> QDoubleSpinBox:
        b = RealSpinBox()
        b.setRange(lo, hi)
        b.setDecimals(decimals)
        b.setSingleStep(1.0 if decimals == 0 or hi > 100 else 0.05)
        b.setValue(float(v))
        b.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        b.setMinimumWidth(44)
        b.setAccessibleName(name)
        was = b.value()
        b.editingFinished.connect(lambda: run(int(b.value()) if decimals == 0 else b.value()) if abs(b.value() - was) > 1e-9 else None)
        return b

    def limits(self, s: str, v: list) -> list[QWidget]:
        out: list[QWidget] = []
        for i, a in enumerate("XYZ"):
            text = QLineEdit("" if v[i] is None else f"{v[i]:g}")
            text.setPlaceholderText(a)
            text.setObjectName(f"bone_{self.c['id']}_{s}_{a}")
            text.setAccessibleName(f"{word(s)} {a}")
            text.setToolTip(f"{a}: empty is no limit")
            text.setMinimumWidth(40)

            def done(i=i, text=text) -> None:
                try:
                    x = float(text.text().replace(",", ".")) if text.text().strip() else None
                except ValueError:
                    x = v[i]
                if x != v[i]:
                    self.set(**{s: [*v[:i], x, *v[i + 1 :]]})
                text.setText("" if x is None else f"{x:g}")

            text.editingFinished.connect(done)
            out.append(text)
        return out

    def objects(self, s: str) -> list[tuple[str, str]]:
        ops = self.win.ops
        if s == "target" and self.c["type"] in ("clamp_to", "follow_path", "spline_ik"):
            names = ops.curves([self.name])
        else:
            names = ops.targets([self.name])[:200]
        return [(k, ops._word(k)) for k in names]

    def bones(self, on: str) -> list[tuple[str, str]]:
        rig = self.win.rig
        if on in ("", self.name):
            return [(j, CT.label(j)) for j in rig.lim.sk.joints if j != self.c["joint"]]
        return [(j, CT.label(j)) for j in self.win.ops.joints(on)]

    def targets(self, s: str) -> list[QWidget]:
        """What is looked at: an object, or a bone of this body or another one."""
        bone = next(b for b, t in PAIRS.items() if t == s)
        on, part = self.v.get(s, ""), self.v.get(bone, "")
        if s == "target" and "bone" not in BC.FIELDS[self.c["type"]]:
            return [self.combo([("", "Choose"), *self.objects(s)], on, lambda x: self.set(target=x or None))]
        own = "\0"
        what = self.combo([("", "Choose" if s == "target" else "None"), (own, "This body"), *self.objects(s)], own if part and on in ("", self.name) else on,
                          lambda x: self.pick(s, bone, x == own, x))  # fmt: skip
        bones = self.bones(on) if part or on else []
        if not bones:
            return [what]
        if on not in ("", self.name):
            bones = [("", "All of it"), *bones]
        which = self.combo(bones, part, lambda x: self.set(**{bone: x or None}), f"{word(s)}: which bone")
        which.setObjectName(f"bone_{self.c['id']}_{bone}")
        return [what, which]

    def pick(self, s: str, bone: str, mine: bool, x: str) -> None:
        self.set(**({s: None, bone: self.v.get(bone) or self.first("c_head")} if mine else {s: x or None, bone: None}))

    def first(self, *best: str) -> str:
        """A bone of this body to start with: one of ``best`` where it has them, never the one that is held."""
        return next(j for j in (*best, "c_spine3", *self.win.rig.lim.sk.joints) if j in self.win.rig.lim.sk.joints and j != self.c["joint"])

    def several(self, ts: list[dict]) -> list[QWidget]:
        """The bones an Armature constraint hangs on, each with its weight."""
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        put = lambda rows: self.set(targets=rows or None)  # noqa: E731
        for i, t in enumerate(ts):
            line = QHBoxLayout()
            line.setSpacing(4)
            line.addWidget(self.combo(self.bones(t.get("target", "")), t["bone"], lambda x, i=i: put([*ts[:i], {**ts[i], "bone": x}, *ts[i + 1 :]]), "Bone"), 1)
            line.addWidget(self.number(t.get("weight", 1.0), 0.0, 1.0, lambda x, i=i: put([*ts[:i], {**ts[i], "weight": x}, *ts[i + 1 :]]), 2, "Weight"))
            line.addWidget(_tool("×", "Let go of this bone", lambda i=i: put([*ts[:i], *ts[i + 1 :]])))
            lay.addLayout(line)
        more = QPushButton("Add Bone")
        more.setObjectName(f"bone_{self.c['id']}_add_bone")
        more.clicked.connect(lambda: put([*ts, {"bone": self.first()}]))
        lay.addWidget(more)
        return [box]


class _Key(QObject):
    """The key button of a number that can be keyed."""

    def __init__(self, one: _One, s: str):
        super().__init__(one)
        self.one, self.s = one, s
        self.button = icon_button("keyframe_hlt", "Key it at this frame")
        self.button.setObjectName(f"bone_{one.c['id']}_{s}_key")
        self.button.setAccessibleName(f"Key {word(s)}")
        self.button.clicked.connect(lambda _=False: one.send(values={s: one.now(s)}, frame=one.frame()))


BENDY = {  # setting: (what the panel calls it, tip, step)
    "ease_in": ("Curve in", "How far the curve holds the way it starts; 1 is usual", 0.1), "ease_out": ("Curve out", "How far it holds the way it ends", 0.1),
    "roll_in": ("Twist in", "Degrees its start is twisted", 5.0), "roll_out": ("Twist out", "Degrees its end is twisted", 5.0),
    "curve_in_x": ("Bow in X", "Meters its first half is pushed aside", 0.01), "curve_in_z": ("Bow in Z", "Meters its first half is pushed forward or back", 0.01),
    "curve_out_x": ("Bow out X", "Meters its second half is pushed aside", 0.01), "curve_out_z": ("Bow out Z", "Meters its second half is pushed forward or back", 0.01),
}  # fmt: skip
SIZES = {"full": "All of it", "fix_shear": "All, never skewed", "aligned": "Along its own axes", "average": "Evenly", "none": "None"}


class Made(QWidget):
    """What the picked bone is made of, and the run of bones it bends in: folded away until it is wanted."""

    def __init__(self, win, joint: str):
        super().__init__()
        self.win, self.joint, self.name = win, joint, win.rig.name
        got = win.engine.bone_settings(self.name, joint, self.frame())
        self.v, self.keyed = got["values"], got["keyed"]
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.lay = lay
        turn = QCheckBox("Inherit Rotation")
        turn.setToolTip("Off: it keeps facing the way it does while the bone it hangs on turns")
        self.add(turn, "rotation")
        skin = QCheckBox("Deform")
        skin.setToolTip("Off: the skin there goes with the bones beside it")
        self.add(skin, "deform")
        for b, k in ((turn, "rotation"), (skin, "deform")):
            b.setChecked(self.v[k])
            b.clicked.connect(lambda x, k=k: self.set(k, bool(x)))
        size = QComboBox()
        for k, w in SIZES.items():
            size.addItem(w, k)
        size.setCurrentIndex(size.findData(self.v["scale"]))
        size.activated.connect(lambda _i: self.set("scale", size.currentData()))
        self.row("Inherit Scale", "How much of the size of the bone before it takes", size, "scale")
        self.row("Bendy", "In how many pieces its skin bends; 1: it stays straight", self.box("segments", 1.0, 0), "segments")
        if self.v["segments"] > 1:
            for k, (word_, tip, step) in BENDY.items():
                key = icon_button("keyframe_hlt", "Key it at this frame")
                key.setObjectName(f"bone_made_{k}_key")
                key.setAccessibleName(f"Key {word_}")
                key.clicked.connect(lambda _=False, k=k: self.send(k, self.at_now(k), key=True))
                self.row(word_, tip, self.box(k, step, 3 if k.startswith("curve") else 1 if k.startswith("roll") else 2), k, key)
        self.curve()

    def frame(self) -> float:
        return float(self.win.slider.value())

    def at_now(self, k: str):
        """A setting at the frame that shows, which may not be the one the page was made at."""
        return self.win.engine.bone_settings(self.name, self.joint, self.frame())["values"][k]

    def add(self, w: QWidget, k: str) -> None:
        w.setObjectName(f"bone_made_{k}")
        self.lay.addWidget(w)

    def row(self, text: str, tip: str, w: QWidget, k: str, *more: QWidget) -> None:
        line = QHBoxLayout()
        line.setContentsMargins(8, 0, 0, 0)
        line.setSpacing(8)
        lab = QLabel(text)
        lab.setMinimumWidth(84)
        line.addWidget(lab)
        w.setObjectName(f"bone_made_{k}")
        w.setAccessibleName(text)
        for x in (lab, w):
            x.setToolTip(tip)
        line.addWidget(w, 1)
        for x in more:
            line.addWidget(x)
        self.lay.addLayout(line)

    def box(self, k: str, step: float, decimals: int) -> QDoubleSpinBox:
        _d, lo, hi = BB.SETTINGS[k]
        b = RealSpinBox()
        b.setRange(lo, hi)
        b.setDecimals(decimals)
        b.setSingleStep(step)
        b.setValue(float(self.v[k]))
        b.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        was = b.value()
        b.editingFinished.connect(lambda: self.set(k, int(b.value()) if k == "segments" else b.value()) if abs(b.value() - was) > 1e-9 else None)
        return b

    def set(self, k: str, v) -> None:
        if v != self.v[k]:
            self.send(k, v, key=k in self.keyed)

    def send(self, k: str, v, key: bool) -> None:
        self.win._graph_edit("set_bone", name=self.name, joint=self.joint, values={k: v}, **({"frame": self.frame()} if key else {}))

    # -- the run of bones it is in ------------------------------------------------------------------------------------
    def curve(self) -> None:
        lim = self.win.rig.lim
        mine = next((x for x in self.win.engine.list_bone_curves(self.name)["curves"] if self.joint in x["joints"]), None)
        if mine is None:
            if sum(i in {int(j) for j in lim._dof_joint} for i in line_through(lim, self.joint)) < 2:
                return
            b = QPushButton("Add Spline IK")
            b.setObjectName("bone_curve_add")
            b.setToolTip("A few points to drag bend this whole run of bones: a tail, a tentacle, a neck or a back")
            b.clicked.connect(lambda: self.win._graph_edit("add_bone_curve", name=self.name, joint=self.joint))
            self.lay.addWidget(b)
            return

        def again(**what) -> None:
            now = {"points": len(mine["points"]), "stretch": mine["stretch"], **what}
            self.win._graph_edit("add_bone_curve", name=self.name, joint=mine["joints"][0], to=mine["joints"][-1], id=mine["id"], **now)

        n = RealSpinBox()
        n.setDecimals(0)
        n.setRange(1, MOST)
        n.setValue(len(mine["points"]))
        n.editingFinished.connect(lambda: again(points=int(n.value())) if int(n.value()) != len(mine["points"]) else None)
        off = _tool("×", "Take the curve off; the bones go back to their pose", lambda: self.win._graph_edit("remove_bone_curve", name=self.name, curve=mine["id"]))
        off.setObjectName("bone_curve_remove")
        self.row("Control Points", "How many points bend this run of bones; drag them in the view", n, "curve_points", off)
        long = QCheckBox("Stretch to End")
        long.setToolTip("Off: the bones keep their lengths")
        long.setChecked(mine["stretch"])
        long.clicked.connect(lambda x: again(stretch=bool(x)))
        self.add(long, "curve_stretch")


def made(win, joint: str, lay: QVBoxLayout) -> None:
    """The fold "Bone" of the picked joint."""
    b = QToolButton()
    b.setObjectName("bone_made")
    b.setText("Bone")
    b.setToolTip("What it takes from the bone before, whether it moves skin, bendy bones, and bending along a curve")
    b.setCheckable(True)
    b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    lay.addWidget(b)
    held = QVBoxLayout()
    lay.addLayout(held)

    def show(yes: bool) -> None:
        win.__dict__["_open_bone_made"] = yes  # stays open while the page is built again
        b.setArrowType(Qt.ArrowType.DownArrow if yes else Qt.ArrowType.RightArrow)
        if yes and not held.count():
            held.addWidget(Made(win, joint))
        elif held.count():
            held.itemAt(0).widget().setVisible(yes)  # ty: ignore[missing-union-attribute]

    b.setChecked(bool(win.__dict__.get("_open_bone_made")))
    show(b.isChecked())
    b.toggled.connect(show)


__all__ = ["MENU", "fill_add", "made", "section"]
