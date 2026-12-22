# SPDX-License-Identifier: GPL-3.0-or-later
"""The Flesh verb's panel (docs/plans/flesh-sim.md, step 5): simulated muscle, fat and skin for the selected character.

Four steps from top to bottom: Set up (one button, nothing to place), Layers (look under the skin), Feel (whole-body
sliders) and Test poses, which play the hard poses, say in words what to look at, and offer the fix. Bake is the same bake as
everywhere. Every action is one flesh command (flesh/commands.py), so it is one undo step and an agent can do the same."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..flesh.check import MOVES
from ..flesh.commands import FLESH_COMMANDS, SLIDERS

STEPS = 100  # of a slider


def _head(text: str) -> QLabel:
    h = QLabel(text)
    h.setObjectName("sectionHead")
    return h

UNDER_SKIN = ("fat", "breasts", "muscles", "bones")  # the layers, from the outside in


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
        row.addWidget(self.setup_btn, 1)
        for b in (self.draft_btn, self.final_btn, self.remove_btn):
            row.addWidget(b)
        lay.addLayout(row)

    def _layer_rows(self, lay) -> None:
        self.layers_head = _head("Layers")
        lay.addWidget(self.layers_head)
        row = QHBoxLayout()
        self.layers: dict[str, QCheckBox] = {}
        for k, label, tip in (("skin", "Skin", "The character's own skin, the final surface"),
                              ("fat", "Fat", "The fat under the skin"),
                              ("breasts", "Breasts", "The breast tissue alone, on the chest muscles"),
                              ("muscles", "Muscles", "The fitted muscles, as the bones carry them"),
                              ("bones", "Bones", "The fitted bones, where the rig puts them")):
            b = self.layers[k] = QCheckBox(label)
            b.setChecked(k == "skin")
            b.setToolTip(tip)
            b.toggled.connect(self.show_layers)
            row.addWidget(b)
        row.addStretch(1)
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
            for m, (said, fix, run) in self.tests.items():
                label, r = MOVES[m][0], d.get("tests", {}).get(m)
                run.setEnabled(idle and on)
                found = (r or {}).get("findings", [])
                said.setText(f"{label}: " + ("not run" if r is None else "good" if not found else ". ".join(f["what"] for f in found)))
                fix.setVisible(bool(found))
                fix.setEnabled(idle and on)
                fix.setToolTip(". ".join(f["fix"] for f in found))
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

    def test(self, moves: list | None) -> None:
        self._send("flesh_test", "Playing the test poses…", moves=moves)

    def fix(self, move: str) -> None:
        """Take the settings this pose's findings ask for (one undo step); run it again to see."""
        found = self.info.get("tests", {}).get(move, {}).get("findings", [])
        settings = {}
        for f in found:
            for k, v in f["settings"].items():
                settings[k] = max(v, settings.get(k, v))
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
                view.flesh_layers = {self.name: {"skin": "skin" in on, **{k: (pts[k], a.tris[k]) for k in UNDER_SKIN if k in on}}}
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
