# SPDX-License-Identifier: GPL-3.0-or-later
"""The window for shapes and drivers (docs/POSING.md, "Shapes and drivers"): "when the elbow bends from 0 to 90, the biceps goes from
0 to 1".

On top are the shapes added to the skin, a slider each. Below is a card for everything that moves something else, written as a sentence:
what it goes by, what it moves, and at which number the one gives which of the other. "Here" takes the number as it is at the playhead,
so nobody needs to know it: pose the body, press Here, say how much."""

from __future__ import annotations

from typing import Any
from functools import partial

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QScrollArea, QSlider, QVBoxLayout, QWidget

from ..character import controls as CT
from ..character import drivers as DR
from ..character import skin_shapes as SS
from .pose_page import _button, _combo, _faint
from .slider_field import NumberBox
from .stage import dialogs as DLG
from .widgets import box_up, section_head
from .widgets import RealSpinBox

GOES_BY = {"turn": "How far a joint turns", "distance": "How far apart two things are", "angle": "How differently two are turned", "place": "Where something is",
           "channel": "Something else on this body", "frame": "The frame number"}  # fmt: skip
MOVES = {"shape": "Skin Shape", "face": "Face", "turn": "Joint", "breath": "Breathing", "ik": "Led by Hand or Foot", "stretch": "Limb Length",
         "constraint": "Bone Constraint", "muscle": "Muscle", "object": "Thing in the scene"}  # fmt: skip
SIDES = {"all": "All Round", "front": "Front", "back": "Back", "outside": "Outside", "inside": "Inside", "up": "Top", "down": "Underneath"}
HOWS = {"sum": "Added up", "average": "Average", "min": "The smallest", "max": "The largest", "expression": "A formula"}
MIXES = {"replace": "Instead of its keys", "add": "Added to its keys", "multiply": "Times its keys"}
UNITS = {"turn": "°", "angle": "°", "distance": " m", "place": " m"}


def _fill(box: QComboBox, rows, now) -> QComboBox:
    for k, word in rows:
        box.addItem(word, k)
    i = box.findData(now)
    if i < 0 and now:
        box.addItem(str(now), now)
        i = box.count() - 1
    box.setCurrentIndex(max(i, 0))
    return box


def _number(name: str, tip: str, v: float, done, suffix: str = "") -> QDoubleSpinBox:
    b = RealSpinBox()
    b.setObjectName(name)
    b.setRange(-1e6, 1e6)
    b.setDecimals(3)
    b.setValue(float(v))
    b.setSuffix(suffix)
    b.setToolTip(tip)
    b.setAccessibleName(tip)
    b.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
    b.setMinimumWidth(76)
    was = b.value()
    b.editingFinished.connect(lambda: done(b.value()) if abs(b.value() - was) > 1e-9 else None)
    return b


class DriverWindow(DLG.StageDialog):
    def __init__(self, win):
        super().__init__(win, "pose_hlt")
        self.win = win
        self.setObjectName("driver_window")
        self.setModal(False)
        self.setWindowTitle("Shape Keys and Drivers")
        self.name: str | None = None
        self.c: Any = None
        self.shapes: dict = {}
        self.drivers: list[dict] = []
        self.opened: set[str] = set()
        self.sliders: dict[str, QSlider] = {}
        self.says: dict[str, QLabel] = {}
        self.bump: dict[str, Any] = {"joint": "l_uparm", "side": "front", "push": 1.0, "radius": 8.0, "name": ""}  # centimetres
        self.pose_file: float | None = None  # the frame a body was last written at
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 4, 12, 12)
        self.note = _faint("Pick a person to add shapes and drivers.")
        lay.addWidget(self.note)
        self.scroller = QScrollArea()
        self.scroller.setWidgetResizable(True)
        self.scroller.setFrameShape(QScrollArea.Shape.NoFrame)
        self.scroller.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        lay.addWidget(self.scroller, 1)
        self.resize(620, 680)
        win.slider.valueChanged.connect(lambda _v: self.isVisible() and self.follow())

    # -- whose ------------------------------------------------------------------------------------------------------------
    def open(self, name: str | None = None) -> None:
        self.show()
        self.pick(name)
        self.raise_()

    def pick(self, name: str | None) -> None:
        self.name = name
        self.reload()

    def _frame(self) -> float:
        return float(self.win.slider.value())

    def _ask(self) -> str:
        """What the scene says now; why it can't, or ""."""
        self.c = next((c for c in self.win.engine.scene.characters if c.name == self.name), None)
        if self.c is None:
            return "Pick a person to add shapes and drivers."
        if not self.win.limits_ready(self.c.package):  # (seconds for a new body; the window reloads this when they are in)
            return "Working out how far the joints reach..."
        try:
            self.shapes = self.win.engine.skin_shapes(self.name, self._frame())["shapes"]
            self.drivers = self.win.engine.list_drivers(self.name, self._frame())["drivers"]
            from ..solvers.character import rig_limits

            self.lim = rig_limits(self.c.package, self.c.limits)
        except Exception as e:  # noqa: BLE001 - a body without a skeleton of its own
            return str(e)
        return ""

    def reload(self) -> None:
        why = self._ask()
        self.note.setText(why)
        self.note.setVisible(bool(why))
        self.scroller.setVisible(not why)
        self.setWindowTitle(f"{self.name}: Shape Keys and Drivers" if not why else "Shape Keys and Drivers")
        self.sliders, self.says = {}, {}
        if why:
            return
        at = self.scroller.verticalScrollBar().value()
        page = QWidget()
        self.v = QVBoxLayout(page)
        self.v.setContentsMargins(0, 0, 8, 0)
        self.v.setSpacing(8)
        self._shapes()
        self._adding()
        self.v.addWidget(section_head("Drivers"))
        if not self.drivers:
            self.v.addWidget(_faint("Nothing yet. A driver lets one thing move another by itself: a bent elbow swells the biceps, a turned wrist opens a box."))
        for d in self.drivers:
            self._card(d)
        row = QHBoxLayout()
        row.addWidget(_button("Add Driver", "Let one thing move another; start from the joint you picked", self.add, "driver_add"))
        row.addStretch(1)
        self.v.addLayout(row)
        self.v.addStretch(1)
        box_up(self.v)
        old = self.scroller.takeWidget()  # (setWidget would delete it at once, under the field that called this)
        self.scroller.setWidget(page)
        if old is not None:
            old.hide()
            old.deleteLater()
        self.scroller.verticalScrollBar().setValue(at)

    def follow(self) -> None:
        """The playhead moved: the numbers of that frame."""
        if self._ask():
            return self.reload()
        if set(self.sliders) != set(self.shapes) or set(self.says) != {d["id"] for d in self.drivers}:
            return self.reload()
        for n, s in self.sliders.items():
            if not s.isSliderDown():
                with QSignalBlocker(s):
                    s.setValue(round(100 * self.shapes[n]["value"]))
        for d in self.drivers:
            self.says[d["id"]].setText(self._now(d))

    # -- the skin's shapes --------------------------------------------------------------------------------------------------
    def _shapes(self) -> None:
        self.v.addWidget(section_head("Shape Keys"))
        if not self.shapes:
            self.v.addWidget(_faint("None yet. Add a swell below, or model one on the body in any program."))
            return
        g = QGridLayout()
        g.setColumnStretch(1, 1)
        for i, (n, got) in enumerate(self.shapes.items()):
            g.addWidget(QLabel(n), i, 0)
            s = self.sliders[n] = QSlider(Qt.Orientation.Horizontal)
            s.setRange(0, 100)
            s.setObjectName(f"shape_{n}")
            s.setAccessibleName(f"How much of {n} shows")
            s.setValue(round(100 * got["value"]))
            led = bool(got["drivers"])
            s.setEnabled(not led)
            s.setToolTip("A driver below moves it" if led else "How much of it shows")
            s.sliderReleased.connect(partial(self._slid, n))
            s.valueChanged.connect(lambda _x, n=n, s=s: None if s.isSliderDown() else self._slid(n))
            g.addWidget(s, i, 1)
            g.addWidget(NumberBox(s, words=lambda x: f"{x}%"), i, 2)
            key = _button("Keyed" if got["keyed"] else "Key", f"Key {n} at the playhead", partial(self._slid, n, True), f"shape_key_{n}")
            key.setEnabled(not led)
            g.addWidget(key, i, 3)
            g.addWidget(_button("Remove", f"Take {n} off, with its keys and drivers", partial(self._go, "remove_skin_shape", shape=n), f"shape_remove_{n}"), i, 4)
        self.v.addLayout(g)

    def _slid(self, n: str, key: bool = False, *_a) -> None:
        moving = self.shapes[n]["keyed"] and len(self._keys(SS.CHANNEL + n)) > 1
        self._go("key_skin_shape", shape=n, value=self.sliders[n].value() / 100, **({"frame": self._frame()} if key or moving else {}))

    def _keys(self, p: str) -> list:
        from ..anim.curve import channel_parts

        return channel_parts(self.c.channels[p])[0] if p in self.c.channels else []

    def _adding(self) -> None:
        g = QGridLayout()
        g.setColumnStretch(1, 1)
        g.setColumnStretch(3, 1)
        picked = self._picked()
        if picked:
            self.bump["joint"] = picked
        joint = _fill(_combo("bump_joint", "The bone whose skin swells"), self._joints(), self.bump["joint"])
        side = _fill(_combo("bump_side", "Which side of it"), SIDES.items(), self.bump["side"])
        joint.activated.connect(lambda _i: self.bump.update(joint=joint.currentData()))
        side.activated.connect(lambda _i: self.bump.update(side=side.currentData()))
        push = _number("bump_push", "How far the skin comes out (below 0: goes in)", self.bump["push"], lambda v: self.bump.update(push=v), " cm")
        push.setRange(-20, 20)
        reach = _number("bump_radius", "How far along the bone it reaches", self.bump["radius"], lambda v: self.bump.update(radius=v), " cm")
        reach.setRange(0.5, 100)
        for b in (push, reach):
            b.setDecimals(1)
        name = QLineEdit(self.bump["name"])
        name.setObjectName("bump_name")
        name.setPlaceholderText("Name")
        name.setAccessibleName("Shape key name")
        name.editingFinished.connect(lambda: self.bump.update(name=name.text().strip()))
        for i, (word, w) in enumerate((("Location", joint), ("Side", side), ("Distance", push), ("Radius", reach))):
            g.addWidget(QLabel(word), i // 2, 2 * (i % 2))
            g.addWidget(w, i // 2, 2 * (i % 2) + 1)
        self.v.addLayout(g)
        row = QHBoxLayout()
        row.addWidget(name, 1)
        row.addWidget(_button("Add Shape Key", "Add this swell as a shape; a slider or a driver shows it", self.add_bump, "bump_add"))
        self.v.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(_button("Save Body to Model On…", "Writes the body as it stands at this frame as an .obj file, for Blender or any other program", self.save_body, "shape_save_body"))
        row.addWidget(_button("Import Shape Key…", "Reads that file back with your changes, as a shape", self.load_body, "shape_from_file"))
        row.addStretch(1)
        self.v.addLayout(row)

    def _fresh(self, word: str) -> str:
        return next(n for n in (word, *(f"{word} {i}" for i in range(2, 999))) if n not in self.shapes)

    def add_bump(self) -> None:
        b = self.bump
        name = self._fresh((b["name"] or CT.label(b["joint"])).replace(".", " "))
        self.bump["name"] = ""
        self._go("add_skin_shape", shape=name, joint=b["joint"], side=b["side"], push=b["push"] / 100, radius=b["radius"] / 100)

    def save_body(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Body to Model On", f"{self.name}.obj", "Model (*.obj)")
        if path:
            self.pose_file = self._frame()
            self._go("save_body_mesh", path=path if path.lower().endswith(".obj") else path + ".obj", frame=self.pose_file)

    def load_body(self) -> None:
        from pathlib import Path

        path, _ = QFileDialog.getOpenFileName(self, "Shape from File", "", "Model (*.obj *.ply *.stl)")
        if path:
            at = self._frame() if self.pose_file is None else self.pose_file
            self._go("add_skin_shape", shape=self._fresh(Path(path).stem.replace(".", " ")), mesh=path, frame=at)

    # -- drivers --------------------------------------------------------------------------------------------------------------
    def _go(self, command: str, *_a, **args) -> None:
        self.win._graph_edit(command, name=self.name, **args)

    def _set(self, d: dict, **what) -> None:
        self._go("set_driver", driver=d["id"], **what)

    def _picked(self) -> str | None:
        rig = self.win.rig
        return rig.joint_of(rig.part) if rig.name == self.name and rig.part and rig.lim is not None else None

    def _joints(self) -> list[tuple[str, str]]:
        return [(j, CT.label(j)) for j in self.lim.sk.joints if not CT.HIDDEN.search(j)]

    def _turns(self, joint: str = "") -> list[tuple[str, str]]:
        """Joints that turn, or the ways one does."""
        if joint:
            return [(d, CT.turn_words(j, d)[0]) for j, d in self.lim.dofs if j == joint]
        return [(j, CT.label(j)) for j in dict.fromkeys(j for j, _d in self.lim.dofs)]

    def _turning(self, joint: str | None) -> str:
        """``joint`` when it turns at all, else one that does."""
        ways = [j for j, _w in self._turns()]
        return joint if joint in ways else "l_lowarm" if "l_lowarm" in ways else ways[-1]

    def _other(self, joint: str, *best: str) -> str:
        """A joint that is not ``joint``: one of ``best`` where the body has them."""
        return next(j for j in (*best, *self.lim.sk.joints) if j in self.lim.sk.joints and j != joint)

    def _places(self) -> list[tuple[str, str]]:
        ops = self.win.ops
        return [*self._joints(), *((DR.OBJECT + k, ops._word(k)) for k in ops.targets([self.name])[:200])]

    def _targets(self, kind: str) -> list[tuple[str, str]]:
        """What of a kind can be moved, as its channel."""
        from ..character import constraints as CO
        from ..character.breath import DIALS
        from ..character.face import find
        from ..rig import bone_constraints as BC

        if kind == "shape":
            return [(f"shape:{n}", n) for n in self.shapes]
        if kind == "face":
            face = find(self.c.package)
            return [] if face is None else [(f"face:{n}", n) for n in face.index]
        if kind == "breath":
            return [(f"breath:{n}", n.capitalize()) for n in DIALS]
        if kind in ("ik", "stretch"):
            from ..character.rig_settings import limb_word, limbs

            have = limbs(self.lim)
            return [(f"{kind}:{k}", limb_word(k, have).capitalize()) for k in have]
        if kind == "constraint":
            return [(CO.channel(x["id"], "influence"), f"{BC.LABELS[x['type']]} on {CT.label(j)}") for j, x in CO.every(self.c.rig)]
        if kind == "muscle":
            return [(f"muscle:{m}", m.replace("_", " ")) for m in sorted(self.win.engine._muscle_names(self.c))]
        if kind == "turn":
            return [(f"turn:{j}.{d}", f"{CT.label(j)}: {CT.turn_words(j, d)[0]}") for j, d in self.lim.dofs]
        return self._settings()

    def _settings(self) -> list[tuple[str, str]]:
        """The numbers of the things in the scene that can be moved."""
        from ..core import nodegraph as G
        from ..core import scene_objects as SO

        data = self.win.engine.scene.graph or {}
        out = []
        for key in SO.records(data):
            node = SO.end_of(data, key)
            if node is None:
                continue
            t = G.NODE_TYPES[data["nodes"][node]["type"]]
            for p, spec in t.params.items():
                if spec.choices or spec.text or spec.toggle:
                    continue
                for x in (".x", ".y", ".z") if spec.vector else ("",):
                    out.append((f"{DR.OBJECT}{node}.{p}{x}", f"{SO.label(data, key)}: {spec.label}{' ' + x[1:].upper() if x else ''}"))
        return out[:400]

    def add(self) -> None:
        """A new driver: by the joint that is picked, moving the first shape nothing moves yet."""
        joint = self._turning(self._picked())
        ways = self._turns(joint)
        free = next((f"shape:{n}" for n, x in self.shapes.items() if not x["drivers"]), None)
        to = free or "breath:effort"
        self._go("add_driver", to=to, reads=[{"kind": "turn", "joint": joint, "dof": ways[0][0]}], map=[[0, 0], [90, 1]])

    def _now(self, d: dict) -> str:
        if d["problem"]:
            return d["problem"]
        if d["mute"]:
            return "Off"
        unit = UNITS.get(d["reads"][0]["kind"], "") if len(d["reads"]) == 1 and d["how"] != "expression" else ""
        return f"Now {d['reads_now']:.4g}{unit} gives {d['gives']:.3g}"

    def _card(self, d: dict) -> None:
        self.v.addSpacing(8)
        k = d["id"]
        row = QHBoxLayout()
        on = QCheckBox("Enabled")
        on.setObjectName(f"{k}_on")
        on.setToolTip("Whether this driver works")
        on.setChecked(not d["mute"])
        on.clicked.connect(lambda x: self._set(d, mute=not x))
        row.addWidget(on)
        row.addStretch(1)
        self.says[k] = says = _faint(self._now(d))
        says.setWordWrap(False)
        row.addWidget(says)
        row.addWidget(_button("Remove", "What it moved goes back to its own keys and settings", partial(self._go, "remove_driver", driver=k), f"{k}_remove"))
        self.v.addLayout(row)
        for i in range(len(d["reads"])):
            self._read(d, i)
        self._to(d)
        self._map(d)
        self._more(d)

    def _line(self, *what, before: int = 18) -> None:
        row = QHBoxLayout()
        row.setContentsMargins(before, 0, 0, 0)
        row.setSpacing(8)
        for w in what:
            row.addWidget(w, 1 if isinstance(w, QComboBox | QLineEdit) else 0)
        self.v.addLayout(row)

    def _read(self, d: dict, i: int) -> None:
        r, k = d["reads"][i], f"{d['id']}_read{i}"

        def put(**what) -> None:
            self._set(d, reads=[{**r, **what} if n == i else x for n, x in enumerate(d["reads"])])

        def kind(new: str) -> None:
            at = self._picked() or r.get("joint") or r.get("of") or ""
            at = at if at in self.lim.sk.joints else self._other("", "l_wrist")
            turns = self._turning(at)
            start = {"turn": {"joint": turns, "dof": self._turns(turns)[0][0]}, "place": {"of": at, "axis": "z", "space": "world"}, "frame": {},
                     "channel": {"channel": "breath:effort"}}.get(new, {"of": at, "to": self._other(at, "c_head", "l_wrist")})  # fmt: skip
            self._set(d, reads=[{"name": r["name"], "kind": new, **start} if n == i else x for n, x in enumerate(d["reads"])])

        def combo(key: str, tip: str, rows, now, run) -> QComboBox:
            b = _fill(_combo(f"{k}_{key}", tip), rows, now)
            b.activated.connect(lambda _i: run(b.currentData()) if b.currentData() != now else None)
            return b

        what = [combo("kind", "What it goes by", GOES_BY.items(), r["kind"], kind)]
        if r["kind"] == "turn":
            what += [combo("joint", "Which joint", self._turns(), r["joint"], lambda j: put(joint=j, dof=self._turns(j)[0][0])),
                     combo("dof", "Which way it turns", self._turns(r["joint"]), r["dof"], lambda x: put(dof=x))]  # fmt: skip
        elif r["kind"] in ("distance", "angle"):
            what += [combo("of", "One of them", self._places(), r["of"], lambda x: put(of=x)), combo("to", "The other", self._places(), r["to"], lambda x: put(to=x))]
        elif r["kind"] == "place":
            what += [combo("of", "What", self._places(), r["of"], lambda x: put(of=x)),
                     combo("axis", "Which way", (("x", "Sideways (X)"), ("y", "Back (Y)"), ("z", "Up (Z)")), r["axis"], lambda x: put(axis=x)),
                     combo("space", "Measured from", (("world", "In the Scene"), ("body", "From the body")), r["space"], lambda x: put(space=x))]  # fmt: skip
        elif r["kind"] == "channel":
            rows = [x for m in ("shape", "face", "breath", "ik", "stretch", "constraint", "muscle") for x in self._targets(m)]
            what += [combo("channel", "Which", rows, r["channel"], lambda x: put(channel=x))]
        if len(d["reads"]) > 1:
            what.append(_button("×", "Remove Variable", lambda: self._set(d, reads=[x for n, x in enumerate(d["reads"]) if n != i]), f"{k}_off"))
        self._line(*what)

    def _to(self, d: dict) -> None:
        now = d["to"].partition(":")[0]
        kinds = _combo(f"{d['id']}_moves", "What kind of thing it moves")
        _fill(kinds, ((m, w) for m, w in MOVES.items() if m == now or self._targets(m)), now)
        which = _fill(_combo(f"{d['id']}_to", "What it moves"), self._targets(now), d["to"])

        def kind(_i) -> None:
            m = kinds.currentData()
            if m != now:
                self._set(d, to=self._targets(m)[0][0], **({"mix": "replace"} if m == "object" else {}))

        kinds.activated.connect(kind)
        which.activated.connect(lambda _i: self._set(d, to=which.currentData()) if which.currentData() != d["to"] else None)
        self._line(QLabel("it moves"), kinds, which)

    def _map(self, d: dict) -> None:
        pts, k = [list(p) for p in d.get("map") or ()], d["id"]
        unit = UNITS.get(d["reads"][0]["kind"], "") if len(d["reads"]) == 1 and d["how"] != "expression" else ""
        for i, (a, b) in enumerate(pts):

            def put(x=None, y=None, i=i) -> None:
                new = [[p[0] if x is None or n != i else x, p[1] if y is None or n != i else y] for n, p in enumerate(pts)]
                self._set(d, map=new)

            what = [QLabel("At"), _number(f"{k}_at{i}", "What it reads", a, lambda v, put=put: put(x=v), unit),
                    _button("Here", "The number as it is at the playhead", lambda put=put: put(x=d["reads_now"]), f"{k}_here{i}"),
                    QLabel("it is"), _number(f"{k}_is{i}", "What it gives there", b, lambda v, put=put: put(y=v))]  # fmt: skip
            if len(pts) > 2:
                what.append(_button("×", "Remove Point", lambda i=i: self._set(d, map=[p for n, p in enumerate(pts) if n != i]), f"{k}_point{i}_off"))
            self._line(*what, QLabel())
        if not pts:
            self._line(_faint("It gives the number as it reads it."))

        def more() -> None:
            x = d["reads_now"]
            if pts and min(abs(x - p[0]) for p in pts) < 1e-3:
                x = pts[-1][0] + (pts[-1][0] - pts[0][0] or 1.0)
            y = DR.mapped(pts, x) if pts else x
            self._set(d, map=[*pts, [x, y]])

        self._line(_button("Add Point", "Adds a point at the current frame", more, f"{k}_point"), QLabel())

    def _more(self, d: dict) -> None:
        k = d["id"]
        more = _button("More", "Go by several things, a formula, and what happens with its own keys", None, f"{k}_more", k in self.opened)
        self._line(more, QLabel())
        box, keep = QWidget(), self.v
        self.v = QVBoxLayout(box)
        self.v.setContentsMargins(0, 0, 0, 0)
        mix = _fill(_combo(f"{k}_mix", "With what is keyed there"), MIXES.items(), d["mix"])
        mix.setEnabled(not d["to"].startswith(DR.OBJECT))
        mix.activated.connect(lambda _i: self._set(d, mix=mix.currentData()) if mix.currentData() != d["mix"] else None)
        how = _fill(_combo(f"{k}_how", "How several become one number"), HOWS.items(), d["how"])

        def way(_i) -> None:
            if (h := how.currentData()) != d["how"]:
                self._set(d, how=h, **({"expression": d.get("expression") or " + ".join(r["name"] for r in d["reads"])} if h == "expression" else {}))

        how.activated.connect(way)
        self._line(QLabel("Mode"), mix, QLabel("combined by"), how)
        if d["how"] == "expression":
            text = QLineEdit(d.get("expression", ""))
            text.setObjectName(f"{k}_expression")
            text.setAccessibleName("Expression")
            text.setToolTip("A formula over " + ", ".join(f"{r['name']} ({GOES_BY[r['kind']].lower()})" for r in d["reads"]) + "; F is the frame. For example: a * 0.5 + sin(F / 10)")
            text.editingFinished.connect(lambda: self._set(d, expression=text.text()) if text.text() != d.get("expression") else None)
            self._line(text)

        def also() -> None:
            names = {r["name"] for r in d["reads"]}
            self._set(d, reads=[*d["reads"], {**d["reads"][-1], "name": next(x for x in "abcdefghijklmnop" if x not in names)}])

        b = _button("Add Input Variable", "Several things together: added up, the largest, or a formula", also, f"{k}_also")
        b.setEnabled(0 < len(d["reads"]) < 16)
        self._line(b, QLabel())
        self.v = keep
        self.v.addWidget(box)
        box.setVisible(k in self.opened)

        def show(yes: bool) -> None:
            box.setVisible(yes)
            (self.opened.add if yes else self.opened.discard)(k)

        more.toggled.connect(show)


__all__ = ["DriverWindow"]
