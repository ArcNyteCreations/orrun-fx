# SPDX-License-Identifier: GPL-3.0-or-later
"""The Flesh verb's panel (docs/plans/flesh-sim.md, step 5): simulated muscle, fat and skin for the selected character.

Four steps from top to bottom: Set up (one button, nothing to place), Layers (look under the skin), Feel (whole-body
sliders) and Test poses, which play the hard poses, say in words what to look at, and offer the fix. Bake is the same bake as
everywhere. Every action is one flesh command (flesh/commands.py), so it is one undo step and an agent can do the same."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..flesh.bust import SOFT
from ..flesh.check import MOVES
from ..flesh.commands import FLESH_COMMANDS, SLIDERS
from ..flesh.parts import OWN, limits, other_side, usual

STEPS = 100  # of a slider


def _head(text: str) -> QLabel:
    h = QLabel(text)
    h.setObjectName("sectionHead")
    return h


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
        self.part: str | None = None  # the muscle or breast being edited
        window.viewport.on_flesh = self.clicked
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        page = QWidget()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(page)
        outer.addWidget(scroll)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(8)
        self.title = QLabel()
        self.title.setObjectName("fleshTitle")
        self.title.setWordWrap(True)
        lay.addWidget(self.title)
        self._setup_rows(lay)
        self._layer_rows(lay)
        self._feel_rows(lay)
        self._part_rows(lay)
        self._test_rows(lay)
        lay.addStretch(1)
        self.reload()

    # -- building -------------------------------------------------------------------------------------------------
    def _setup_rows(self, lay) -> None:
        lay.addWidget(_head("Set up"))
        row = QHBoxLayout()
        self.setup_btn = QPushButton("Set up flesh")
        self.setup_btn.setObjectName("primary")
        self.setup_btn.setToolTip("Fit real bones and muscles inside this body and fill it with tissue. Nothing to place by "
                                  "hand; the first time takes a few minutes")
        self.setup_btn.clicked.connect(lambda: self.setup(self.quality()))
        self.draft_btn, self.final_btn = QPushButton("Draft"), QPushButton("Final")
        for b, q, tip in ((self.draft_btn, "draft", "Coarser tissue: quick looks and test poses"),
                          (self.final_btn, "final", "Finer tissue for the shot, about four times the work")):
            b.setCheckable(True)
            b.setAutoExclusive(True)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, q=q: self._pick_quality(q))
        self.draft_btn.setChecked(True)
        self.remove_btn = QPushButton("Switch off")
        self.remove_btn.setToolTip("Back to the normal skin; the fitted anatomy is kept for next time")
        self.remove_btn.clicked.connect(lambda: self._send("flesh_remove"))
        lay.addWidget(self.setup_btn)  # a row of its own: the four side by side are wider than the sidebar
        for b in (self.draft_btn, self.final_btn, self.remove_btn):
            row.addWidget(b, 1)
        lay.addLayout(row)

    def _layer_rows(self, lay) -> None:
        self.layers_head = _head("Layers")
        lay.addWidget(self.layers_head)
        row = QGridLayout()
        row.setColumnStretch(3, 1)
        self.layers: dict[str, QCheckBox] = {}
        for i, (k, label, tip) in enumerate((("skin", "Skin", "The character's own skin, the final surface"),
                              ("fat", "Fat", "The fat under the skin"),
                              ("breasts", "Soft parts", "The breasts, and male genitals when the mesh has them"),
                              ("muscles", "Muscles", "The fitted muscles, as the bones carry them"),
                              ("bones", "Bones", "The fitted bones, where the rig puts them"))):
            b = self.layers[k] = QCheckBox(label)
            b.setChecked(k == "skin")
            b.setToolTip(tip)
            b.toggled.connect(self.show_layers)
            row.addWidget(b, i // 3, i % 3)
        lay.addLayout(row)

    def _feel_rows(self, lay) -> None:
        lay.addWidget(_head("Feel"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(1, 1)
        self.sliders: dict[str, QSlider] = {}
        self.values: dict[str, QLabel] = {}
        for i, (k, (label, *_rest, tip)) in enumerate(SLIDERS.items()):
            s = self.sliders[k] = QSlider(Qt.Orientation.Horizontal)
            s.setRange(0, STEPS)
            s.setToolTip(tip)
            s.setAccessibleName(label)
            v = self.values[k] = QLabel()
            v.setMinimumWidth(36)
            v.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            s.valueChanged.connect(lambda x, k=k: self._slid(k, x))
            s.sliderReleased.connect(lambda k=k: self._set_slider(k))
            grid.addWidget(QLabel(label), i, 0)
            grid.addWidget(s, i, 1)
            grid.addWidget(v, i, 2)
        lay.addLayout(grid)
        self.floor_box = QCheckBox("Floor presses")
        self.floor_box.setToolTip("The ground flattens the flesh that lies on it")
        self.floor_box.toggled.connect(lambda x: None if self._loading else self._send("flesh_set", settings={"floor": bool(x)}))
        lay.addWidget(self.floor_box)

    def _part_rows(self, lay) -> None:
        lay.addWidget(_head("One part"))
        self.part_box = QComboBox()
        self.part_box.addItems(["Click a muscle or soft part, or pick one", *SOFT, *sorted(OWN)])
        self.part_box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.part_box.setMinimumContentsLength(16)
        self.part_box.setToolTip("Settings for one muscle or soft part only. With the skin off, click it in the view")
        self.part_box.activated.connect(lambda i: self.pick(self.part_box.itemText(i) if i else None))
        lay.addWidget(self.part_box)
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(1, 1)
        self.part_rows: dict[str, tuple[QLabel, QSlider, QLabel]] = {}
        for i, (k, (label, tip)) in enumerate(PART_WORDS.items()):
            s = QSlider(Qt.Orientation.Horizontal)
            s.setRange(0, STEPS)
            s.setToolTip(tip)
            s.setAccessibleName(f"Part {label.lower()}")
            v = QLabel()
            v.setMinimumWidth(36)
            v.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            s.valueChanged.connect(lambda _x, k=k: self._part_slid(k))
            s.sliderReleased.connect(lambda k=k: self._set_part(k))
            self.part_rows[k] = (QLabel(label), s, v)
            for c, w in enumerate(self.part_rows[k]):
                grid.addWidget(w, i, c)
        lay.addLayout(grid)
        row = QHBoxLayout()
        self.both = QCheckBox("Left and right together")
        self.both.setChecked(True)
        self.usual_btn = QPushButton("Back to usual")
        self.usual_btn.setToolTip("This part follows the whole-body settings again")
        self.usual_btn.clicked.connect(lambda: self._send("flesh_part", part=self.part, values=None, both=self.both.isChecked()))
        row.addWidget(self.both, 1)
        row.addWidget(self.usual_btn)
        lay.addLayout(row)

    def _show_part(self, idle: bool, on: bool) -> None:
        self.part_box.setEnabled(on)
        self.part_box.setCurrentText(self.part) if self.part else self.part_box.setCurrentIndex(0)
        lim = limits(self.part) if self.part else {}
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
        self.both.setVisible(bool(lim) and other_side(self.part or "") != self.part)
        self.usual_btn.setVisible(bool(lim))
        self.usual_btn.setEnabled(idle and on and bool(own))

    def _test_rows(self, lay) -> None:
        lay.addWidget(_head("Test poses"))
        self.tests: dict[str, tuple[QLabel, QPushButton, QPushButton]] = {}
        grid = QGridLayout()
        grid.setColumnStretch(0, 1)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        for i, (m, (label, _turns)) in enumerate(MOVES.items()):
            said = QLabel()
            said.setWordWrap(True)
            fix = QPushButton("Fix")
            fix.clicked.connect(lambda _=False, m=m: self.fix(m))
            run = QPushButton("Run")
            run.setToolTip(f"Play this pose on the flesh and measure it: {label.lower()}")
            run.clicked.connect(lambda _=False, m=m: self.test([m]))
            self.tests[m] = (said, fix, run)
            grid.addWidget(said, i, 0)
            grid.addWidget(fix, i, 1)
            grid.addWidget(run, i, 2)
        lay.addLayout(grid)
        row = QHBoxLayout()
        self.test_btn = QPushButton("Run all poses")
        self.test_btn.setToolTip("Play every hard pose and measure it; nothing in the scene changes")
        self.test_btn.clicked.connect(lambda: self.test(None))
        self.bake_btn = QPushButton("Bake")
        self.bake_btn.setToolTip("Bake the shot with the flesh, like any other simulation")
        self.bake_btn.clicked.connect(lambda: self.win.bake())
        row.addWidget(self.test_btn, 1)
        row.addWidget(self.bake_btn)
        lay.addLayout(row)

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
        if self.busy:
            text = self.busy
        elif self.name is None:
            text = "Select a character to give it real muscle, fat and skin."
        elif not d:
            text = f"{self.name} can't be read."
        elif d["refusal"]:
            text = f"{self.name} can't have simulated flesh: {d['refusal']}."
        elif on:
            text = f"{self.name}: flesh is on, {d['quality']} quality. Bake or play to see it move."
        elif d["fitted"]:
            text = f"{self.name}: bones and muscles are fitted. Set up to switch the flesh on."
        else:
            text = f"{self.name}: not set up yet."
        self.title.setText(text)
        self._loading = True
        try:
            can = idle and bool(d) and not d.get("refusal")
            self.setup_btn.setEnabled(can and not (on and d["quality"] == self.quality() and d["built"]))
            self.setup_btn.setText("Set up flesh" if not on else "Set up again" if not d["built"] else "Ready" if d["quality"] == self.quality() else f"Change to {self.quality()}")
            if on and d["quality"] in ("draft", "final") and self.sender() not in (self.draft_btn, self.final_btn):
                (self.final_btn if d["quality"] == "final" else self.draft_btn).setChecked(True)
                self.setup_btn.setText("Ready" if d["built"] else "Set up again")
                self.setup_btn.setEnabled(can and not d["built"])
            for b in (self.draft_btn, self.final_btn):
                b.setEnabled(can)
            self.remove_btn.setEnabled(idle and on)
            fitted = bool(d.get("fitted"))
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
            for m, (said, fix, run) in self.tests.items():
                label, r = MOVES[m][0], d.get("tests", {}).get(m)
                run.setEnabled(idle and on)
                found = (r or {}).get("findings", [])
                said.setText(f"{label}: " + ("not run" if r is None else "good" if not found else ". ".join(f["what"] for f in found)))
                fix.setVisible(any(f["settings"] for f in found))
                fix.setEnabled(idle and on)
                fix.setToolTip(". ".join(f["fix"] for f in found))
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
        self._send("flesh_setup", "Setting up the flesh…", quality=quality)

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
        """Edit this muscle or breast, and light it up."""
        self.part = part
        if part is not None and self.info.get("fitted"):
            layer = "breasts" if part in SOFT else "muscles"
            for k, want in ((layer, True), ("skin", False), ("fat", False)):
                if self.layers[k].isChecked() != want:
                    self.layers[k].setChecked(want)
        self._show()

    def clicked(self, o, d) -> bool:
        """A click in the view with the skin off: the part under it, or none."""
        a = next(iter(self._held.values()), None)
        layers = self.win.viewport.flesh_layers.get(self.name, {})
        if a is None or self.name in self.win.viewport.hidden or layers.get("skin", True) or not self.info.get("on"):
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

    def test(self, moves: list | None) -> None:
        self._send("flesh_test", "Playing the test poses…", moves=moves)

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
        if self.name is not None and self.isVisible() and on != {"skin"}:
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
