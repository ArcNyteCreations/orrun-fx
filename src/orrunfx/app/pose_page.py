# SPDX-License-Identifier: GPL-3.0-or-later
"""The Pose page (docs/RIG_MODE.md, docs/plans/control-rig.md step 4): posing the selected character by hand.

From top to bottom: controls on or off, key, rest, mirror and flip; the body as a map of dots (click one to pick it) with a switch for
each group of controls; the picked joint's card (every way it turns, in plain words, with a slider, a number to type and a lock, and
X, Y, Z in any order for a joint that turns every way); its hand (ready shapes, curl, spread); its foot (heel to toe); how its limb
travels between keys; what happens at the body's limits; and below that the tools for in-betweens, muscles, motion capture and the pose
library (rig_lens.py). Everything that is dragged here shows on the body at once and is keyed when it is let go, one undo step."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..character import controls as CT
from ..character import rig_settings as RS
from . import rig_lens
from .names import RIG as NAMES
from .theme import TOKENS

HAND_WORDS = {"thumb": "Thumb", "index": "Index", "middle": "Middle", "ring": "Ring", "pinky": "Little"}
LIMIT_WORDS = {"warn": ("Warn", "Past what this body can do, the control turns red; the pose stays as you made it"),
               "stop": ("Stop", "Poses are kept inside what this body can do"), "off": ("Off", "No limits and no warnings")}  # fmt: skip
WAY_WORDS = {"turn": ("Turn", "From key to key every joint turns: the hand swings in an arc and moves with the body (FK)"),
             "drag": ("Hold in space", "From key to key the hand or foot goes straight there and stays put when the body moves: a hand "
                                       "on a table, a foot on a pedal (IK). Nothing moves at the frame you switch")}  # fmt: skip
LOOKS = {"": "Usual shape", "ring": "Ring", "body": "Wide ring", "box": "Box", "dot": "Dot", "diamond": "Diamond", "cross": "Cross", "arrow": "Arrow"}
COLOURS = {"": "By room left", "#4cc6e0": "Cyan", "#f5a82e": "Amber", "#5fd38a": "Green", "#d77ad0": "Pink", "#7fb3ff": "Blue"}
MAP_H = 210


def _head(text: str) -> QLabel:
    h = QLabel(text)
    h.setObjectName("sectionHead")
    return h


def _faint(text: str = "") -> QLabel:
    f = QLabel(text)
    f.setObjectName("faint")
    f.setWordWrap(True)
    return f


def _button(text: str, tip: str, run=None, name: str = "", check: bool | None = None) -> QPushButton:
    b = QPushButton(text)
    b.setToolTip(tip)
    b.setAccessibleName(text)
    if name:
        b.setObjectName(name)
    if check is not None:
        b.setCheckable(True)
        b.setChecked(check)
    if run is not None:
        b.clicked.connect(lambda on=False: run(on) if check is not None else run())
    return b


def _combo(name: str, tip: str) -> QComboBox:
    c = QComboBox()
    c.setObjectName(name)
    c.setToolTip(tip)
    c.setAccessibleName(tip)
    c.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    c.setMinimumContentsLength(8)
    return c


class BodyMap(QWidget):
    """The body from the front as dots, one per control: click one to pick it."""

    picked = Signal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("rig_map")
        self.setFixedHeight(MAP_H)
        self.setMouseTracking(True)
        self.setAccessibleName("The body's controls")
        self.setToolTip("Click a dot to pick that joint")
        self.dots: dict[str, tuple[float, float]] = {}  # joint -> across, up, both 0..1 of the body's height
        self.lines: list[tuple[str, str]] = []
        self.on: str | None = None
        self.over: str | None = None
        self.shown: set[str] = set()

    def fill(self, dots, lines, on, shown) -> None:
        self.dots, self.lines, self.on, self.shown = dots, lines, on, set(shown)
        self.update()

    def spot(self, joint: str) -> QPointF:
        """Where a joint's dot is on the map."""
        across = [p[0] for p in self.dots.values()]
        tall = self.height() - 20.0
        s = min(tall, (self.width() - 24.0) / max(max(across) - min(across), 1e-6))
        x, y = self.dots[joint]
        return QPointF(0.5 * self.width() + s * (x - 0.5 * (max(across) + min(across))), 0.5 * (self.height() + s) - s * y)

    def near(self, at) -> str | None:
        best = min(((float(np.hypot(p.x() - at.x(), p.y() - at.y())), j) for j in self.dots for p in [self.spot(j)] if j in self.shown), default=None)
        return best[1] if best and best[0] < 14 else None

    def mouseMoveEvent(self, e) -> None:
        j = self.near(e.position())
        if j != self.over:
            self.over = j
            self.setToolTip(CT.label(j) if j else "Click a dot to pick that joint")
            self.update()

    def leaveEvent(self, _e) -> None:
        self.over = None
        self.update()

    def mousePressEvent(self, e) -> None:
        j = self.near(e.position())
        if j:
            self.picked.emit(j)

    def paintEvent(self, _e) -> None:
        if not self.dots:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(TOKENS["border"]), 2))
        for a, b in self.lines:
            if a in self.dots and b in self.dots:
                p.drawLine(self.spot(a), self.spot(b))
        for j in self.dots:
            hot = j in (self.on, self.over)
            c = QColor(TOKENS["accent"] if j == self.on else TOKENS["text"] if j == self.over else TOKENS["text.dim"])
            if j not in self.shown:
                c.setAlpha(60)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(c)
            r = 6.0 if hot else 4.0
            p.drawEllipse(self.spot(j), r, r)
        p.end()


class PosePage(QWidget):
    """``window``: the main window (``engine``, ``send``, ``rig``, ``slider``)."""

    def __init__(self, window):
        super().__init__(window)
        self.win = window
        self.setObjectName("posePage")
        self.setAccessibleName("Pose")
        self._about: tuple | None = None
        self._loading = False
        self.turn_rows: dict[tuple[str, str], dict] = {}
        self.sliders: dict[str, QSlider] = {}
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 4, 8, 4)
        outer.setSpacing(6)
        self.who = QLabel()
        self.who.setObjectName("title")
        outer.addWidget(self.who)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(self.scroll, 1)
        self.reload()

    # ---------------------------------------------------------------- building
    def reload(self) -> None:
        """Show the selected character: built anew when what there is to show changed, else only the numbers."""
        name, obj = self._thing()
        rig = self.win.rig
        about = (name, rig.on, rig.part, repr(obj.get("rig")) if obj else "", obj.get("limits") if obj else "", rig.name if rig.lim is not None else None)
        if about == self._about and name is not None and self._typing():
            self.follow()
            return
        at = self.scroll.verticalScrollBar().value() if self._about and self._about[0] == name else 0
        self._about = about
        self.turn_rows, self.sliders = {}, {}
        page = QWidget()
        page.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lay = QVBoxLayout(page)
        self.lay.setContentsMargins(0, 4, 4, 8)
        self.lay.setSpacing(6)
        if name is None:
            self.who.setText("Pose")
            self.lay.addWidget(_faint("Select a character to pose it. Every joint gets a control on the body: drag it, or pick it and turn its rings."))
            self.lay.addWidget(_button("Make a person", "The Person page: make someone to pose", lambda: self.win.show_person(True)))
        else:
            self.who.setText(name)
            self._tools()
            if rig.on and rig.name == name and rig.lim is not None:
                self._map(obj)
                self._joint(obj)
                self._hand()
                self._foot()
                self._travel(obj)
                self._limits(obj)
            else:
                self.lay.addWidget(_faint("Switch the controls on to pose the body with the mouse or by numbers."))
            rig_lens.fill(self.win, name, obj, self.lay)
        self.lay.addStretch(1)
        old = self.scroll.takeWidget()
        self.scroll.setWidget(page)
        if old is not None:
            old.deleteLater()
        self.lay.activate()
        self.scroll.verticalScrollBar().setValue(at)
        self.follow()

    def _thing(self):
        name = getattr(self.win, "selected", None)
        if not name:
            return None, None
        try:
            obj = self.win.engine.get_object(name)
        except Exception:  # noqa: BLE001 - removed meanwhile
            return None, None
        return (name, obj) if obj.get("kind") == "character" else (None, None)

    def _typing(self) -> bool:
        """A number is being typed, or a slider held: the rows stay under it."""
        f = self.focusWidget()
        return (isinstance(f, QDoubleSpinBox) and f.hasFocus()) or any(s.isSliderDown() for s in self.findChildren(QSlider))

    def _row(self, *widgets, stretch: bool = True) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(4)
        for w in widgets:
            row.addWidget(w)
        if stretch:
            row.addStretch(1)
        self.lay.addLayout(row)
        return row

    def _tools(self) -> None:
        rig = self.win.rig
        self.on_btn = _button(NAMES["tool"], NAMES["tool_tip"], rig.set_on, "rig_tool", rig.on)
        self.on_btn.clicked.connect(lambda _=False: self.win._fill_props())
        acts = [_button(NAMES[k], NAMES[f"{k}_tip"], run, f"rig_{k}") for k, run in (("key", rig.key), ("reset", rig.reset), ("mirror", rig.mirror), ("flip", rig.flip))]
        for b in acts:
            b.setEnabled(rig.on)
        self._row(self.on_btn, acts[0])
        self._row(*acts[1:])

    def _map(self, obj: dict) -> None:
        rig, lim = self.win.rig, self.win.rig.lim
        t = lim.world(np.zeros((1, lim.D)))[1][0]
        every = [c for c in rig.info.values() if not c.group.endswith("hand")]
        at = {c.joint: t[lim.sk.index(c.joint)] for c in every}
        low = min(p[2] for p in at.values())
        tall = max(max(p[2] for p in at.values()) - low, 1e-6)
        wide = np.ptp([p[0] for p in at.values()]), np.ptp([p[1] for p in at.values()])
        i = 0 if wide[0] >= wide[1] else 1  # from the front, or a body longer than it is wide from the side
        self.map = BodyMap()
        self.map.fill({j: (float(p[i]) / tall, float(p[2] - low) / tall) for j, p in at.items()}, rig.bones, rig.part, rig.controls)
        self.map.picked.connect(rig.pick)
        self.lay.addWidget(self.map)
        groups = [*dict.fromkeys(c.group for c in rig.info.values()), *obj.get("rig", {}).get("groups", {})]
        hidden = set(obj.get("rig", {}).get("hidden", ()))
        grid = QGridLayout()
        grid.setSpacing(4)
        self.groups: dict[str, QPushButton] = {}
        for k, g in enumerate(sorted(groups, key=lambda g: CT.GROUPS.index(g) if g in CT.GROUPS else 99)):
            b = _button(g, f"Show or hide the controls of: {g.lower()}", lambda on, g=g: self._show_group(g, on), f"rig_group_{g}", g not in hidden)
            grid.addWidget(b, k // 2, k % 2)
            self.groups[g] = b
        self.lay.addLayout(grid)
        mine = rig.info[rig.part].group if rig.part in rig.info else None
        only = _button("Only this part", f"Hide every control but those of: {(mine or 'the picked joint').lower()}",
                       lambda: self._setup(hidden=[g for g in groups if g != mine]), "rig_solo")
        only.setEnabled(mine is not None and len(groups) > 1)
        every_ = _button("Show all", "Show every control again", lambda: self._setup(hidden=[]), "rig_show_all")
        every_.setEnabled(bool(hidden))
        self._row(only, every_)

    def _show_group(self, g: str, on: bool) -> None:
        now = set(self._thing()[1].get("rig", {}).get("hidden", ()))
        self._setup(hidden=sorted(now - {g} if on else now | {g}))

    def _setup(self, **what) -> None:
        self.win._graph_edit("rig_setup", name=self.win.rig.name, **what)

    def _slider(self, name: str, tip: str, lo: float, hi: float, edit, joint: str | None = None) -> QSlider:
        """A slider that shows on the body as it moves and keys when it is let go. ``edit(q, value)`` answers the new pose."""
        rig = self.win.rig
        s = QSlider(Qt.Orientation.Horizontal)
        s.setObjectName(f"rig_{name}")
        s.setRange(round(lo), round(hi))
        s.setToolTip(tip)
        s.setAccessibleName(tip)

        def moved(v: int) -> None:
            if self._loading:
                return
            rig.edit(lambda q: edit(q, float(v)), joint)
            if not s.isSliderDown():  # an arrow key or a click on the track
                rig.end_edit()

        s.valueChanged.connect(moved)
        s.sliderReleased.connect(rig.end_edit)
        self.sliders[name] = s
        return s

    def _joint(self, obj: dict) -> None:
        rig, lim = self.win.rig, self.win.rig.lim
        pick = _combo("rig_joint", "The joint to turn")
        pick.addItem("Pick a joint", None)
        for c in sorted(rig.info.values(), key=lambda c: (CT.GROUPS.index(c.group), c.label)):
            pick.addItem(c.label, c.joint)
        pick.setCurrentIndex(max(0, pick.findData(rig.part)))
        pick.activated.connect(lambda _i: pick.currentData() and rig.pick(pick.currentData()))
        self.lay.addWidget(_head("Joint"))
        self._row(pick, stretch=False)
        own = rig.info.get(rig.part)
        if own is None:
            self.lay.addWidget(_faint("Click a control on the body or a dot above. A second click on the body holds that joint in place."))
            return
        card = CT.on_card(lim, own.turns)
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(2)
        grid.setColumnStretch(0, 1)
        locks = obj.get("rig", {}).get("locks", {})
        for i, (k, j, d) in enumerate(card):
            what, low, high = CT.turn_words(j, d)
            lo, hi = float(lim.range_lo[k]), float(lim.range_hi[k])
            shut = d in locks.get(j, ())
            tip = f"{what}: {low} or {high}, {lo:.0f}° to {hi:.0f}° on this body"
            s = self._slider(f"turn_{j}_{d}", tip, min(lo, -1), max(hi, 1), lambda q, v, k=k: _put(q, k, v), own.turns)
            box = self._number(f"rig_angle_{j}_{d}", tip, lambda v, j=j, d=d: self._typed(j, {d: v}))
            lock = _button("Lock", f"{what}: no drag turns it (typed numbers still do)",
                           lambda on, j=j, d=d: self._setup(locks={j: sorted(set(locks.get(j, ())) | {d} if on else set(locks.get(j, ())) - {d})}),
                           f"rig_lock_{j}_{d}", shut)  # fmt: skip
            words, ends = QLabel(what), _faint(f"{low} | {high}")
            words.setToolTip(tip)
            ends.setAlignment(Qt.AlignmentFlag.AlignRight)
            line = QHBoxLayout()
            line.addWidget(words)
            line.addWidget(ends, 1)
            grid.addLayout(line, 2 * i, 0, 1, 3)
            grid.addWidget(s, 2 * i + 1, 0)
            grid.addWidget(box, 2 * i + 1, 1)
            grid.addWidget(lock, 2 * i + 1, 2)
            s.setEnabled(not shut)
            self.turn_rows[j, d] = {"slider": s, "box": box, "k": k}
        self.lay.addLayout(grid)
        self.xyz: list[QDoubleSpinBox] = []
        if len(CT.dofs_at(lim, own.turns)) == 3:
            order = _combo("rig_order", "The order X, Y and Z are applied in, as in Blender")
            order.setMinimumContentsLength(4)
            order.addItems(CT.ORDERS)
            self.order = obj.get("rig", {}).get("order", {}).get(own.turns, "XYZ")
            order.setCurrentText(self.order)
            order.activated.connect(lambda _i: self._setup(order={own.turns: order.currentText()}))
            for a in "XYZ":
                b = self._number(f"rig_{a}", f"{own.label}, turned about {a} from rest", lambda v, a=a: self._typed(own.turns, {a: v}))
                b.setPrefix(f"{a} ")
                self.xyz.append(b)
            self._row(*self.xyz, order, stretch=False)
        look = obj.get("rig", {}).get("look", {}).get(own.joint, {})
        shape, colour = _combo("rig_look_shape", "The control's shape"), _combo("rig_look_colour", "The control's colour")
        for box, words, now in ((shape, LOOKS, look.get("shape", "")), (colour, COLOURS, look.get("colour", ""))):
            for key, word in words.items():
                box.addItem(word, key)
            box.setCurrentIndex(max(0, box.findData(now)))
        size = self._number("rig_look_size", "The control's size, times the usual", None)
        size.setSuffix(" ×")
        size.setRange(0.2, 5.0)
        size.setSingleStep(0.1)
        size.setValue(float(look.get("size", 1.0)))

        def dress(*_a) -> None:
            new = {"shape": shape.currentData(), "colour": colour.currentData(), "size": size.value() if abs(size.value() - 1.0) > 1e-3 else 0}
            self._setup(look={own.joint: {k: v for k, v in new.items() if v}})

        shape.activated.connect(dress)
        colour.activated.connect(dress)
        size.editingFinished.connect(lambda: None if abs(size.value() - float(look.get("size", 1.0))) < 1e-3 else dress())
        self._row(shape, colour, size, stretch=False)

    def _number(self, name: str, tip: str, done) -> QDoubleSpinBox:
        b = QDoubleSpinBox()
        b.setObjectName(name)
        b.setToolTip(tip)
        b.setAccessibleName(tip)
        b.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        b.setRange(-720.0, 720.0)
        b.setDecimals(1)
        b.setSuffix("°")
        b.setFixedWidth(64)
        b.setKeyboardTracking(False)
        if done is not None:
            b.valueChanged.connect(lambda v: None if self._loading else done(float(v)))
        return b

    def _typed(self, joint: str, angles: dict) -> None:
        self.win._graph_edit("pose_joint", name=self.win.rig.name, joint=joint, angles=angles, frame=float(self.win.slider.value()), live=self.win.rig.live)

    def _side(self) -> str:
        """The side of the picked control, "l" for a joint in the middle."""
        return CT.bare(self.win.rig.part or "")[0] or "l"

    def _hand(self) -> None:
        rig, lim, side = self.win.rig, self.win.rig.lim, self._side()
        own = rig.info.get(rig.part)
        if own is None or not own.group.endswith(("hand", "arm")) or not CT.has_hand(lim, side):
            return
        self.lay.addWidget(_head(f"{CT.SIDES[side]} hand"))
        grid = QGridLayout()
        grid.setSpacing(4)
        for i, shape in enumerate(CT.SHAPES):
            b = _button(shape, f"{CT.SIDES[side]} hand: {shape.lower()}, keyed at this frame",
                        lambda shape=shape: self.win._graph_edit("pose_hand", name=rig.name, side=side, shape=shape, frame=float(self.win.slider.value()), live=rig.live),
                        f"rig_hand_{shape}")  # fmt: skip
            grid.addWidget(b, i // 3, i % 3)
        self.lay.addLayout(grid)
        rows = QGridLayout()
        rows.setColumnStretch(1, 1)
        for i, (key, word, tip) in enumerate((("curl", "Curl", "Every finger, flat to a tight fist"), ("spread", "Spread", "Fingers together to wide apart"),
                                              *((f, HAND_WORDS[f], f"{HAND_WORDS[f]}: flat to closed") for f in CT.HAND))):  # fmt: skip
            if key == "spread":
                put = lambda q, v: CT.set_hand(lim, q, side, spread=v / 100.0)  # noqa: E731
            elif key == "curl":
                put = lambda q, v: CT.set_hand(lim, q, side, v / 100.0)  # noqa: E731
            else:
                put = lambda q, v, key=key: CT.set_hand(lim, q, side, {key: v / 100.0})  # noqa: E731
            rows.addWidget(QLabel(word), i, 0)
            rows.addWidget(self._slider(f"hand_{key}", tip, 0, 100, put), i, 1)
        self.lay.addLayout(rows)

    def _foot(self) -> None:
        rig, lim, side = self.win.rig, self.win.rig.lim, self._side()
        own = rig.info.get(rig.part)
        if own is None or not own.group.endswith("leg") or not CT.has_foot(lim, side):
            return
        self.lay.addWidget(_head(f"{CT.SIDES[side]} foot"))
        self._row(QLabel("Heel"), self._slider("foot_roll", "Roll the foot: on its heel, flat, up on its toes", *CT.ROLL, lambda q, v: CT.set_roll(lim, q, side, v)),
                  QLabel("Toes"), stretch=False)  # fmt: skip

    def _choice(self, words: dict, now: str, name: str, run) -> None:
        row = []
        for key, (word, tip) in words.items():
            b = _button(word, tip, lambda _on, key=key: run(key), f"rig_{name}_{key}", key == now)
            row.append(b)
        self._row(*row)

    def _travel(self, obj: dict) -> None:
        rig = self.win.rig
        limb = next((k for k, js in RS.limbs(rig.lim).items() if rig.part in js or (rig.part in rig.info and rig.info[rig.part].turns in js)), None)
        if limb is None:
            return
        self.lay.addWidget(_head(f"Between keys, the {CT.SIDES[limb[0]].lower()} {limb[2:]}"))
        frame = float(self.win.slider.value())
        now = RS.way_at(obj.get("rig", {}), limb, frame * self._per_frame())
        self._choice(WAY_WORDS, now, "way", lambda way: self.win._graph_edit("limb_travel", name=rig.name, limb=limb, way=way, frame=float(self.win.slider.value())))

    def _per_frame(self) -> float:
        c = self.win.engine.scene.find(self.win.rig.name)
        return float(c.fps) / float(self.win.engine.scene.settings.fps) if c is not None else 1.0

    def _limits(self, obj: dict) -> None:
        self.lay.addWidget(_head("At the body's limits"))
        self._choice(LIMIT_WORDS, obj.get("limits", "warn"), "limits", lambda m: self._setup(limits=m))

    # ---------------------------------------------------------------- following
    def follow(self) -> None:
        """The numbers as the body stands now (a drag in the view moves them)."""
        rig = self.win.rig
        if rig.lim is None or rig.q is None or not (self.turn_rows or self.sliders):
            return
        self._loading = True
        try:
            for r in self.turn_rows.values():
                v = float(rig.q[r["k"]])
                if not r["slider"].isSliderDown():
                    with QSignalBlocker(r["slider"]):
                        r["slider"].setValue(round(v))
                if not r["box"].hasFocus():
                    with QSignalBlocker(r["box"]):
                        r["box"].setValue(v)
            own = rig.info.get(rig.part)
            if own is not None and self.turn_rows and getattr(self, "xyz", None):
                for b, v in zip(self.xyz, CT.read_xyz(rig.lim, rig.q, own.turns, self.order), strict=True):
                    if not b.hasFocus():
                        with QSignalBlocker(b):
                            b.setValue(float(v))
            if "hand_curl" in self.sliders:
                h = CT.read_hand(rig.lim, rig.q, self._side())
                self._set("hand_spread", 100 * h["spread"])
                self._set("hand_curl", 100 * float(np.mean(list(h["curl"].values()))))
                for f, v in h["curl"].items():
                    self._set(f"hand_{f}", 100 * v)
            if "foot_roll" in self.sliders:
                self._set("foot_roll", CT.read_roll(rig.lim, rig.q, self._side()))
        finally:
            self._loading = False

    def _set(self, name: str, v: float) -> None:
        s = self.sliders[name]
        if not s.isSliderDown():
            with QSignalBlocker(s):
                s.setValue(round(v))


def _put(q, k: int, v: float) -> np.ndarray:
    q = np.array(q, float)
    q[k] = v
    return q


__all__ = ["BodyMap", "PosePage"]
