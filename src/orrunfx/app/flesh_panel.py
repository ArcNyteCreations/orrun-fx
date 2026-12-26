# SPDX-License-Identifier: GPL-3.0-or-later
"""The Muscles page (docs/plans/control-rig.md, step 7): real bones, muscle and fat for the selected character, for someone
who has never rigged anything.

From top to bottom: who it is about and one button with the next thing to do; Look inside (skin, fat, muscles, bones, each click peels
the body down to that layer); the muscle or bone clicked in the view, what it does in plain words, its own sliders and a way straight to
posing the joint it moves; the whole body's sliders; and Test poses, which say what is wrong, show it on the body and offer the fix.
Every action is one flesh command (flesh/commands.py), so it is one undo step and an agent can do the same."""

from __future__ import annotations

from typing import Any

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..flesh.bust import SOFT
from ..flesh.check import MOVES
from ..flesh.commands import FLESH_COMMANDS, SLIDERS
from ..flesh.parts import OWN, limits, other_side, usual
from ..flesh.words import about, joint_of, plain
from .theme import TOKENS

STEPS = 100  # of a slider


def _head(text: str) -> QLabel:
    h = QLabel(text)
    h.setObjectName("sectionHead")
    return h


def _faint(text: str = "") -> QLabel:
    f = QLabel(text)
    f.setObjectName("faint")
    f.setWordWrap(True)
    return f


def _line() -> QFrame:
    f = QFrame()
    f.setFrameShape(QFrame.Shape.HLine)
    f.setFixedHeight(1)
    f.setStyleSheet(f"background: {TOKENS['border']}; border: none;")
    return f


def _button(text: str, tip: str, run, primary: bool = False) -> QPushButton:
    b = QPushButton(text)
    if primary:
        b.setObjectName("primary")
    b.setAccessibleName(text)
    b.setToolTip(tip)
    b.clicked.connect(lambda _=False: run())
    return b


class _Dot(QLabel):
    """A small light: grey not looked at, green good, amber look here."""

    COLOURS = {"none": "text.faint", "good": "state.cached", "look": "state.warning"}

    def __init__(self):
        super().__init__()
        self.setFixedSize(8, 8)
        self.say("none")

    def say(self, state: str) -> None:
        self.state = state
        self.setStyleSheet(f"background: {TOKENS[self.COLOURS[state]]}; border-radius: 4px;")


UNDER_SKIN = ("fat", "breasts", "muscles", "bones")  # the layers, from the outside in
PART_WORDS = {"size": ("Size", "Smaller to larger"), "firmness": ("Firmness", "Soft to firm"),
              "strength": ("Flex strength", "How hard this muscle tightens"),
              "support": ("Support", "Bare to a firm bra"), "bounce": ("Bounce", "None to a little more than natural; 1 is natural")}


class FleshPanel(QWidget):
    """``window``: the main window (``engine``, ``send``, ``bake``, ``viewport``)."""

    def __init__(self, window):
        super().__init__(window)
        self.win = window
        self.setObjectName("fleshPanel")
        self.name: str | None = None
        self.info: dict = {}
        self.busy = ""  # the command being worked on
        self._loading = False
        self._held: dict = {}
        self._framed: str | None = None
        self.part: str | None = None  # the muscle, soft part or bone looked at
        self.step = "setup"  # what the button at the top does
        self._seen = None
        window.viewport.on_flesh = self.clicked
        self.shown: str | None = None  # the test pose on show
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 4, 8, 4)
        outer.setSpacing(8)
        self.who = QLabel()
        self.who.setObjectName("title")
        self.title = _faint()
        self.title.setObjectName("fleshTitle")
        outer.addWidget(self.who)
        outer.addWidget(self.title)
        self._setup_rows(outer)
        outer.addWidget(_line())
        page = QWidget()
        page.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)  # never wider than the sidebar
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(page)
        self.rest = scroll  # what there is to do once the muscles are in
        outer.addWidget(scroll, 1)
        self.promise = _faint("Bones and muscles from real anatomy are fitted inside the body for you. Nothing is placed by hand, the outside "
                              "stays as it is, and everything can be switched off again.")
        outer.addWidget(self.promise)
        self.room = QWidget()
        outer.addWidget(self.room, 1)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 4, 4, 8)
        lay.setSpacing(8)
        self.when_on: list[QWidget] = []  # what only means something while the muscles are switched on
        for make in (self._layer_rows, self._part_rows, self._feel_rows, self._test_rows):
            box = QWidget()
            rows = QVBoxLayout(box)
            rows.setContentsMargins(0, 0, 0, 0)
            rows.setSpacing(8)
            if make != self._layer_rows:
                rows.addWidget(_line())
            make(rows)
            lay.addWidget(box)
            if make in (self._feel_rows, self._test_rows):
                self.when_on.append(box)
        lay.addStretch(1)
        self.reload()

    # -- building -------------------------------------------------------------------------------------------------
    def _setup_rows(self, lay) -> None:
        self.setup_btn = _button("Put in muscles", "Fit real bones and muscles inside this body and fill it with tissue. The first time takes a few minutes",
                                 self.next_step, primary=True)
        self.setup_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        lay.addWidget(self.setup_btn)
        row = QHBoxLayout()
        row.setSpacing(4)
        self.draft_btn, self.final_btn = QPushButton("Quick"), QPushButton("Best")
        for b, q, tip in ((self.final_btn, "final", "For the shot, and to judge how a body bends"),
                          (self.draft_btn, "draft", "About four times quicker and coarser: joints fold less cleanly")):
            b.setCheckable(True)
            b.setAutoExclusive(True)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, q=q: self._pick_quality(q))
            row.addWidget(b)
        self.final_btn.setChecked(True)
        row.addStretch(1)
        self.pose_btn = _button("Pose", "Go to posing: drag hands, feet and joints; the muscles follow when the shot is baked", self.pose)
        row.addWidget(self.pose_btn)
        lay.addLayout(row)

    def _layer_rows(self, lay) -> None:
        self.layers_head = _head("Look inside")
        lay.addWidget(self.layers_head)
        row = QHBoxLayout()
        row.setSpacing(4)
        self.layers: dict[str, QPushButton] = {}
        for k, label, tip in (("skin", "Skin", "The body as it is seen"), ("fat", "Fat", "The fat under the skin"), ("breasts", "Soft", "Soft parts: breasts, and male genitals when the mesh has them"),
                              ("muscles", "Muscle", "Every muscle; click one to see what it does"), ("bones", "Bone", "The skeleton; click a bone to pose with it")):
            b = self.layers[k] = QPushButton(label)
            b.setCheckable(True)
            b.setChecked(k == "skin")
            b.setAccessibleName(f"Show {label.lower()}")
            b.setToolTip(f"{tip}. Ctrl and click: show or hide only this")
            b.clicked.connect(lambda _=False, k=k: self._peel(k))
            b.toggled.connect(self.show_layers)
            b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            b.setStyleSheet("padding-left: 2px; padding-right: 2px; min-width: 0px;")
            row.addWidget(b)
        lay.addLayout(row)

    def _slider_row(self, grid: QGridLayout, i: int, name: str, tip: str) -> tuple[QLabel, QSlider, QLabel]:
        s = QSlider(Qt.Orientation.Horizontal)
        s.setObjectName("shape")
        s.setRange(0, STEPS)
        s.setToolTip(tip)
        v = QLabel()
        v.setObjectName("mono")
        v.setMinimumWidth(40)
        v.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        lab = QLabel(name)
        lab.setObjectName("fieldLabel")
        lab.setToolTip(tip)
        for c, w in enumerate((lab, s, v)):
            grid.addWidget(w, i, c)
        return lab, s, v

    @staticmethod
    def _grid() -> QGridLayout:
        g = QGridLayout()
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(6)
        g.setColumnStretch(1, 1)
        g.setColumnMinimumWidth(0, 104)
        return g

    def _feel_rows(self, lay) -> None:
        lay.addWidget(_head("Whole body"))
        grid = self._grid()
        self.sliders: dict[str, QSlider] = {}
        self.values: dict[str, QLabel] = {}
        for i, (k, (label, *_rest, tip)) in enumerate(SLIDERS.items()):
            _lab, s, v = self._slider_row(grid, i, label, tip)
            self.sliders[k], self.values[k] = s, v
            s.setAccessibleName(label)
            s.valueChanged.connect(lambda x, k=k: self._slid(k, x))
            s.sliderReleased.connect(lambda k=k: self._set_slider(k))
        lay.addLayout(grid)
        self.floor_box = QCheckBox("The floor flattens what lies on it")
        self.floor_box.toggled.connect(lambda x: None if self._loading else self._send("flesh_set", settings={"floor": bool(x)}))
        lay.addWidget(self.floor_box)

    def _part_rows(self, lay) -> None:
        lay.addWidget(_head("One muscle or bone"))
        self.part_box = QComboBox()
        self.part_box.addItem("Click one, or pick here", None)
        for n in [*SOFT, *sorted(OWN, key=plain)]:
            self.part_box.addItem(plain(n), n)
        self.part_box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.part_box.setMinimumContentsLength(16)
        self.part_box.setAccessibleName("One muscle")
        self.part_box.activated.connect(lambda i: (self.pick(self.part_box.itemData(i)), self.face_part()))
        lay.addWidget(self.part_box)
        self.part_about = _faint()
        lay.addWidget(self.part_about)
        grid = self._grid()
        self.part_rows: dict[str, tuple[QLabel, QSlider, QLabel]] = {}
        for i, (k, (label, tip)) in enumerate(PART_WORDS.items()):
            self.part_rows[k] = self._slider_row(grid, i, label, tip)
            s = self.part_rows[k][1]
            s.setAccessibleName(f"Part {label.lower()}")
            s.valueChanged.connect(lambda _x, k=k: self._part_slid(k))
            s.sliderReleased.connect(lambda k=k: self._set_part(k))
        lay.addLayout(grid)
        self.both = QCheckBox("Left and right together")
        self.both.setChecked(True)
        lay.addWidget(self.both)
        row = QHBoxLayout()
        self.part_pose = _button("Pose this joint", "Go to posing with the joint this muscle moves picked", self.pose_part)
        self.usual_btn = _button("Back to usual", "This part follows the whole-body sliders again",
                                 lambda: self._send("flesh_part", part=self.part, values=None, both=self.both.isChecked()))
        row.addWidget(self.part_pose)
        row.addWidget(self.usual_btn)
        row.addStretch(1)
        lay.addLayout(row)

    def _show_part(self, idle: bool, on: bool) -> None:
        self.part_box.setEnabled(on)
        i = self.part_box.findData(self.part) if self.part else 0
        self.part_box.setCurrentIndex(max(i, 0))
        lim = self._limits()
        own = self.info.get("settings", {}).get("parts", {}).get(self.part, {}) if self.part else {}
        for k, row in self.part_rows.items():
            for w in row:
                w.setVisible(k in lim)
            if k in lim:
                lo, hi = lim[k]
                x = own.get(k, usual(self.part or "")[k])
                row[1].setEnabled(idle and on)
                row[1].setValue(round(STEPS * (x - lo) / (hi - lo)))
                row[2].setText(f"{x:.2f}")
        bone = bool(self.part) and not lim
        self.part_about.setText((f"{plain(self.part or '')}. " if bone else "") + about(self.part) if self.part else "")
        self.part_about.setVisible(bool(self.part))
        self.both.setVisible(bool(lim) and other_side(self.part or "") != self.part)
        self.part_pose.setVisible(bool(self.part) and joint_of(self.part or "") is not None)
        self.usual_btn.setVisible(bool(lim) and bool(own))
        self.usual_btn.setEnabled(idle and on)

    def _limits(self) -> dict:
        """The settings of the picked part; a bone has none."""
        try:
            return limits(self.part) if self.part else {}
        except KeyError:
            return {}

    def _test_rows(self, lay) -> None:
        top = QHBoxLayout()
        top.addWidget(_head("Test poses"))
        top.addStretch(1)
        self.test_btn = _button("Try all", "Play every hard pose and look for folds, holes and spikes; nothing in the scene changes", lambda: self.test(None))
        top.addWidget(self.test_btn)
        lay.addLayout(top)
        self.tests: dict[str, tuple] = {}
        for m, (label, _turns) in MOVES.items():
            row = QHBoxLayout()
            row.setSpacing(8)
            dot, said = _Dot(), QLabel(label)
            see = _button("Show", f"See the body in this pose, with what is wrong lit up: {label.lower()}", lambda m=m: self.see(m))
            see.setCheckable(True)
            run = _button("Try", f"Play this pose and look for faults: {label.lower()}", lambda m=m: self.test([m]))
            row.addWidget(dot)
            row.addWidget(said, 1)
            row.addWidget(see)
            row.addWidget(run)
            lay.addLayout(row)
            what = _faint()
            fix = _button("Fix", "", lambda m=m: self.fix(m))
            under = QHBoxLayout()
            under.setContentsMargins(16, 0, 0, 0)
            under.addWidget(what, 1)
            under.addWidget(fix)
            lay.addLayout(under)
            self.tests[m] = (dot, what, see, fix, run)
        self.bake_btn = _button("Bake the shot", "Work the whole shot out with muscles, fat and skin, like any other simulation", lambda: self.win.bake())
        self.remove_btn = _button("Switch off", "Back to the plain skin; the fitted bones and muscles are kept for next time", lambda: self._send("flesh_remove"))
        end = QHBoxLayout()
        end.addWidget(self.bake_btn)
        end.addStretch(1)
        end.addWidget(self.remove_btn)
        lay.addSpacing(8)
        lay.addLayout(end)

    # -- state ----------------------------------------------------------------------------------------------------
    def _character(self) -> str | None:
        """The selected character, else the scene's only one."""
        names = [c.name for c in self.win.engine.scene.characters]
        sel = getattr(self.win, "selected", None)
        return sel if sel in names else names[0] if len(names) == 1 else None

    def quality(self) -> str:
        return "final" if self.final_btn.isChecked() else "draft"

    def reload(self) -> None:
        self.name, self.info = self._character(), {}
        if self.name is not None:
            try:
                self.info = self.win.engine.flesh_info(self.name)
            except Exception:  # noqa: BLE001 - a scene mid-load or a package that is gone: say what to do, never fail
                self.info = {}
        self._show()

    def _show(self) -> None:
        d, on = self.info, bool(self.info.get("on"))
        idle = not self.busy
        found = {m: r.get("findings", []) for m, r in d.get("tests", {}).items()}
        wrong = [m for m, f in found.items() if f]
        self.who.setText(self.name or "Nobody picked")
        if self.busy:
            text = self.busy
        elif self.name is None:
            text = "Click a character to give it real bones, muscles and fat."
        elif not d:
            text = "This character can't be read."
        elif d["refusal"]:
            text = f"No muscles for this one: {d['refusal']}."
        elif not on:
            text = "Bones and muscles are ready, but switched off." if d["fitted"] else "No bones or muscles inside yet."
        elif not d["built"]:
            text = "The body changed, so its muscles have to be put in again."
        elif wrong:
            text = f"Muscles are in. {len(wrong)} of {len(found)} poses tried need a look, below."
        elif found:
            text = f"Muscles are in, and {'every pose' if len(found) == len(MOVES) else f'{len(found)} of {len(MOVES)} poses'} tried bends cleanly."
        else:
            text = "Muscles are in. Try the test poses to see how the body bends."
        self.title.setText(text)
        self._loading = True
        try:
            can = idle and bool(d) and not d.get("refusal")
            fitted = bool(d.get("fitted"))
            if on and d["quality"] in ("draft", "final") and self.sender() not in (self.draft_btn, self.final_btn):
                (self.final_btn if d["quality"] == "final" else self.draft_btn).setChecked(True)
            self.step = "setup" if not on or not d["built"] or d["quality"] != self.quality() else "test" if len(found) < len(MOVES) else "bake"
            if on and d["quality"] == "custom" and d["built"] and self.sender() not in (self.draft_btn, self.final_btn):
                self.step = "test" if len(found) < len(MOVES) else "bake"
            self.setup_btn.setText({"setup": "Switch the muscles on" if not on and fitted else "Put in muscles" if not on else "Put them in again" if not d["built"] else f"Change to {'best' if self.quality() == 'final' else 'quick'}",
                                    "test": "Try the test poses", "bake": "Bake the shot"}[self.step])
            self.setup_btn.setEnabled(can)
            for b in (self.draft_btn, self.final_btn):
                b.setEnabled(can)
            fresh = not on and not d.get("fitted")
            self.rest.setVisible(not fresh)
            self.promise.setVisible(fresh and bool(d) and not d.get("refusal"))
            self.room.setVisible(fresh)
            self.pose_btn.setVisible(bool(d))
            self.remove_btn.setVisible(on)
            self.remove_btn.setEnabled(idle and on)
            for w in self.when_on:
                w.setVisible(on)
            for k in UNDER_SKIN:
                self.layers[k].setEnabled(fitted)
                if not fitted:
                    self.layers[k].setChecked(False)
            for k, s in self.sliders.items():
                s.setEnabled(idle and on)
                s.setValue(round(STEPS * d.get("sliders", {}).get(k, 0.5)))
                self.values[k].setText(f"{s.value() / STEPS:.2f}")
            self.floor_box.setEnabled(idle and on)
            self.floor_box.setChecked(bool(d.get("settings", {}).get("floor", True)))
            for m, (dot, what, see, fix, run) in self.tests.items():
                bad = found.get(m, [])
                run.setEnabled(idle and on)
                dot.say("none" if m not in found else "look" if bad else "good")
                what.setText(". ".join(f["what"] for f in bad))
                what.setVisible(bool(bad))
                see.setVisible(m in found)
                see.setChecked(self.shown == m and m in found)
                fix.setVisible(any(f["settings"] for f in bad))
                fix.setEnabled(idle and on)
                fix.setToolTip(". ".join(f["fix"] for f in bad if f["settings"]))
            if self.shown is not None and self.shown not in found:
                self.shown = None
            self._show_part(idle, on)
            self.test_btn.setEnabled(idle and on)
            self.bake_btn.setEnabled(idle and on)
        finally:
            self._loading = False
        self.show_layers()

    def progress(self, name: str, message: str) -> None:
        if name in FLESH_COMMANDS and self.busy:
            self.busy = message
            self.title.setText(message)

    def on_done(self, name: str) -> None:
        """A flesh command (or anything that changes the scene) finished or failed."""
        if name in FLESH_COMMANDS:
            self.busy = ""
        self.reload()

    def selected(self) -> None:
        """Another object is selected: work on that character."""
        if self.isVisible() and self._character() != self.name:
            self.part = None
            self.reload()

    def showEvent(self, e):
        super().showEvent(e)
        self.reload()

    # -- actions --------------------------------------------------------------------------------------------------
    def _send(self, command: str, busy: str = "", **args) -> None:
        if self.name is None or self.busy or self._loading:
            return
        self.busy = busy
        self.win.send(command, name=self.name, **args)
        if busy:
            self._show()

    def setup(self, quality: str) -> None:
        self._send("flesh_setup", "Getting ready…", quality=quality)

    def _pick_quality(self, _q: str) -> None:
        self._show()

    def _slid(self, k: str, x: int) -> None:
        self.values[k].setText(f"{x / STEPS:.2f}")
        if not self._loading and not self.sliders[k].isSliderDown():  # arrow keys, wheel, a click in the groove
            self._set_slider(k)

    def _set_slider(self, k: str) -> None:
        t = self.sliders[k].value() / STEPS
        if abs(t - self.info.get("sliders", {}).get(k, -1)) > 0.004:
            self._send("flesh_set", sliders={k: t})

    def _part_value(self, k: str) -> float:
        lo, hi = limits(self.part or "")[k]
        x = lo + (hi - lo) * self.part_rows[k][1].value() / STEPS
        like = usual(self.part or "")[k]
        return like if abs(x - like) < 0.6 * (hi - lo) / STEPS else round(x, 3)  # the usual value can be hit again

    def _part_slid(self, k: str) -> None:
        if self._loading or self.part is None:
            return
        self.part_rows[k][2].setText(f"{self._part_value(k):.2f}")
        if not self.part_rows[k][1].isSliderDown():
            self._set_part(k)

    def _set_part(self, k: str) -> None:
        x = self._part_value(k)
        own = self.info.get("settings", {}).get("parts", {})
        part = self.part or ""
        for n in (part, other_side(part)) if self.both.isChecked() else (part,):
            if abs(own.get(n, {}).get(k, usual(n)[k]) - x) > 1e-6:
                self._send("flesh_part", part=self.part, values={k: x}, both=self.both.isChecked())
                return

    def pick(self, part: str | None) -> None:
        """Look at this muscle, soft part or bone, and light it up."""
        self.part = part
        if part is not None and self.info.get("fitted"):
            self.shown = None
            layer = "breasts" if part in SOFT else "muscles" if part in OWN else "bones"
            for k, want in ((layer, True), ("skin", False), ("fat", False)):
                if self.layers[k].isChecked() != want:
                    self.layers[k].setChecked(want)
        self._show()

    def face_part(self) -> None:
        """Turn the view to the side of the body the picked part lies on, near enough to see it."""
        a, layers = next(iter(self._held.values()), None), self.win.viewport.flesh_layers.get(self.name, {})
        got = a.part_tris(self.part) if a is not None and self.part else None
        if got is None or got[0] not in layers:
            return
        pts, cam = layers[got[0]][0], self.win.viewport.camera
        own = pts[np.unique(got[1])]
        mid, lo, hi = own.mean(0), own.min(0), own.max(0)
        near = pts[np.abs(pts[:, 2] - mid[2]) < 0.03]  # the limb or trunk at that height, on that side
        near = near[np.linalg.norm(near[:, :2] - mid[:2], axis=1) < 0.12]
        out = (mid - (near.mean(0) if len(near) else pts.mean(0)))[:2]
        if np.linalg.norm(out) < 0.004:
            out = np.array([0.0, -1.0])
        cam.yaw, cam.pitch = float(np.arctan2(-out[1], -out[0])), np.radians(8.0)
        room = np.maximum(hi - lo, 0.2) / 2
        cam.frame(mid - room, mid + room)
        self.win.viewport.update()

    def clicked(self, o, d) -> bool:
        """A click in the view with the skin off: the part under it, or none."""
        a = next(iter(self._held.values()), None)
        layers = self.win.viewport.flesh_layers.get(self.name, {})
        if a is None or self.name in self.win.viewport.hidden or layers.get("skin", True) or not self.info.get("fitted"):
            return False
        from .picking import ray_triangle_hit

        hits = [(*h, k) for k in UNDER_SKIN if k in layers and (k != "fat" or "breasts" not in layers) and (h := ray_triangle_hit(o, d, *layers[k]))]
        part = a.part_at(min(hits)[2], min(hits)[1]) if hits else None
        if part is None or self._in_front(o, d) < min(hits)[0]:
            return False
        self.pick(part)
        return True

    def _in_front(self, o, d) -> float:
        """How far along a click the nearest garment or solid body is."""
        from .picking import object_boxes, ray_obb, ray_triangle_hit

        view, scene = self.win.viewport, self.win.engine.scene
        solid = {b.name for b in scene.rigid_boxes}
        far = [h[0] for c in view.cloth().values() if (h := ray_triangle_hit(o, d, c["points"], c["triangles"]))]
        far += [t for n, c, R, half in object_boxes(scene, view.snapshot, view.hidden) if n in solid and (t := ray_obb(o, d, c, R, half)) is not None]
        return min(far, default=float("inf"))

    def next_step(self) -> None:
        """The one button at the top: what comes next for this body."""
        if self.step == "setup":
            self.setup(self.quality())
        elif self.step == "test":
            self.test(None)
        else:
            self.win.bake()

    def _peel(self, layer: str) -> None:
        """Take off everything above ``layer``; what lies under it stays. With Ctrl only that one changes."""
        from PySide6.QtWidgets import QApplication

        if QApplication.keyboardModifiers() & Qt.KeyboardModifier.ControlModifier:
            return  # the click has turned it over already
        order = ["skin", *UNDER_SKIN]
        self.shown = None
        for i, k in enumerate(order):
            want = k == layer if layer == "skin" else i >= order.index(layer)
            if k == "fat" and layer == "breasts":
                want = False
            b = self.layers[k]
            b.blockSignals(True)
            b.setChecked(want and b.isEnabled())
            b.blockSignals(False)
        self._show()

    def pose(self, joint: str | None = None) -> None:
        """Over to posing, with the skin back on; ``joint``: that one picked."""
        self._peel("skin")
        self.win.pose_character(self.name, joint)

    def pose_part(self) -> None:
        self.pose(joint_of(self.part or ""))

    def see(self, move: str) -> None:
        """The body as a test pose left it, in the view, with what is wrong lit up; again: back to the shot."""
        self.shown = None if self.shown == move else move
        self._show()
        if self.shown is not None:
            box = self._seen[2] if self._seen is not None else None
            if box is not None:
                self.win.viewport.camera.frame(*box)
                self.win.viewport.update()

    def test(self, moves: list | None) -> None:
        self._send("flesh_test", "Trying the poses…", moves=moves)

    def fix(self, move: str) -> None:
        """Take the settings this pose's findings ask for (one undo step); run it again to see."""
        found = self.info.get("tests", {}).get(move, {}).get("findings", [])
        settings = {}
        for f in found:
            for k, v in f["settings"].items():
                settings[k] = max(v, settings.get(k, v)) if k != "fat" else v
        if settings:
            self._send("flesh_set", settings=settings)

    def moved(self) -> None:
        """Another frame shows: the layers follow it."""
        if self.win.viewport.flesh_layers:
            self.show_layers()

    def show_layers(self, *_a) -> None:
        """Hand the viewport the layers to draw at the frame it shows."""
        view = self.win.viewport
        on = {k for k, b in self.layers.items() if b.isChecked()}
        view.flesh_layers = {}
        self._seen = None
        if self.name is not None and self.isVisible() and self.shown is not None:
            self._seen = self.win.engine.flesh_seen(self.name, self.shown)
        if self._seen is not None:
            (points, faces), bad, _box = self._seen
            here: dict[str, Any] = {"skin": False, "tested": (points, faces)}
            if bad.any():
                here["part"] = "tested", faces[bad], faces[~bad]
            view.flesh_layers = {self.name: here}
        elif self.name is not None and self.isVisible() and on != {"skin"}:
            from ..flesh.view import anatomy_at

            snap = view.snapshot  # the frame the skin is drawn at
            t = snap.time if snap is not None else self.win.slider.value() / float(self.win.engine.scene.settings.fps)
            try:
                mesh = view.characters().get(self.name, {}).get("mesh") if snap is not None else None
                want = {"bones"} | (on & set(UNDER_SKIN))  # the bones also say where the body is
                got = anatomy_at(self.win.engine.scene, self.name, t, self._held, mesh["points"] if mesh else None, want)
            except Exception:  # noqa: BLE001 - a package being rewritten: no layers this time
                got = None
            if got is not None:
                a, pts = got
                shows: dict[str, Any] = {"skin": "skin" in on, **{k: (pts[k], a.tris[k]) for k in UNDER_SKIN if k in on}}
                view.flesh_layers = {self.name: shows}
                lit = a.part_tris(self.part) if self.part else None
                if lit is not None:
                    shows["part"] = lit
                shown = view.characters().get(self.name, {}).get("mesh") if view.snapshot is not None else None
                if not shown and self.name != self._framed and len(view.flesh_layers[self.name]) > 1:
                    self._framed = self.name  # nothing cooked, so nothing to look at yet: bring the body into the shot, once
                    b = pts["bones"]
                    view.camera.frame(b.min(0), b.max(0))
        view.update()

    def hideEvent(self, e):
        super().hideEvent(e)
        self.win.viewport.flesh_layers = {}
        self.win.viewport.update()
