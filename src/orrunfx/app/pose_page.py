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
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..character import controls as CT
from ..character import rig_settings as RS
from . import bone_panel, rig_lens
from .joint_tree import JointTree, Row
from .names import RIG as NAMES
from .rig_controls import side_token
from .slider_field import NumberBox
from .widgets import box_up, section_head
from .theme import TOKENS
from .widgets import RealSpinBox

HAND_WORDS = {"thumb": "Thumb", "index": "Index", "middle": "Middle", "ring": "Ring", "pinky": "Little"}
LIMIT_WORDS = {"warn": ("Warn", "Past what this body can do, the control turns red; the pose stays as you made it"),
               "stop": ("Stop", "Poses are kept inside what this body can do"), "off": ("Off", "No limits and no warnings")}  # fmt: skip
LEAD_WORDS = {0.0: ("FK", "Turn the shoulder, elbow and wrist one by one: the hand swings in an arc and moves with the body"),
              1.0: ("IK", "Drag the box round it: the {end} goes straight from key to key and stays where it is when the body moves, "
                                      "a hand on a table, a foot on a pedal. Nothing moves at the frame you switch")}  # fmt: skip
FOLLOWS = {"world": "World", "root": "Hips", "c_spine3": "Chest", "c_head": "Head"}
LOOKS = {"": "Usual Shape", "ring": "Ring", "body": "Wide Ring", "box": "Box", "dot": "Dot", "diamond": "Diamond", "cross": "Cross", "arrow": "Arrow"}
COLOURS = {"": "By Side", **{str(TOKENS[f"rig.pick.{c.lower()}"]): c for c in ("Cyan", "Amber", "Green", "Pink", "Blue")}}
MAP_H = 210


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
        outer.setSpacing(8)
        self.who = QLabel()
        self.who.setObjectName("title")
        outer.addWidget(self.who)
        self.scroller = QScrollArea()
        self.scroller.setWidgetResizable(True)
        self.scroller.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(self.scroller, 1)
        self.joints = JointTree()  # kept from one building of the page to the next, with what is open in it
        self.joints.picked.connect(lambda j: self.win.rig.pick(j), Qt.ConnectionType.QueuedConnection)  # (the page is built anew by it)
        self.joints.asked.connect(self._joint_menu)
        self.reload()

    # ---------------------------------------------------------------- building
    def reload(self) -> None:
        """Show the selected character: built anew when what there is to show changed, else only the numbers."""
        name, obj = self._thing()
        rig, weights = self.win.rig, self.win.weights
        about = (weights.on, weights.joint, name, rig.on, rig.part, repr(obj.get("rig")) if obj else "", obj.get("limits") if obj else "", rig.name if rig.lim is not None else None,
                 tuple(sorted(rig.led.items())), tuple(sorted(rig.follows.items())), tuple(rig.root4) if rig.part == "master" else ())
        if about == self._about and name is not None and self._typing():
            self.follow()
            return
        at = self.scroller.verticalScrollBar().value() if self._about and self._about[2] == name else 0
        self._about = about
        self.turn_rows, self.sliders = {}, {}
        for tree in (self.joints, weights.tree):
            tree.setParent(self)
            tree.hide()
        page = QWidget()
        page.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lay = QVBoxLayout(page)
        self.lay.setContentsMargins(0, 4, 4, 8)
        self.lay.setSpacing(8)
        self.who.setVisible(name is not None)  # (the panel's own title already says Pose)
        if name is None:
            self.lay.addWidget(_faint("Select a character to pose it. Every joint gets a control on the body: drag it, or pick it and turn its rings."))
            self.lay.addWidget(_button("Add Person", "The Person page: make someone to pose", lambda: self.win.show_person(True)))
        else:
            self.who.setText(name)
            self._tools()
            if rig.painting() and weights.net is not None:
                weights.section(self)
            elif rig.on and rig.name == name and rig.lim is not None:
                self._map(obj)
                if rig.part == "master":
                    self._whole()
                self._joint(obj)
                self._hand()
                self._foot()
                self._leads(obj)
                self._constraints()
                self._limits(obj)
            else:
                self.lay.addWidget(_faint("Switch the controls on to pose the body with the mouse or by numbers."))
            if not rig.painting():
                rig_lens.fill(self.win, name, obj, self.lay)
        box_up(self.lay)
        self.lay.addStretch(1)
        old = self.scroller.takeWidget()
        self.scroller.setWidget(page)
        if old is not None:
            old.deleteLater()
        self.lay.activate()
        self.scroller.verticalScrollBar().setValue(at)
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
        head = _button("Head…", "The face in a window of its own: dots, sliders, expressions and talking", lambda: self.win.show_head(rig.name or self.win.selected), "rig_head")
        hands = _button("Hands…", "The hands in a window of their own: a dot on every knuckle, sliders and ready shapes", lambda: self.win.show_hand(), "rig_hands")
        breath = _button("Breathing…", "How they breathe, on top of any pose: asleep to gasping, held breaths, sighs", lambda: self.win.show_breath(rig.name or self.win.selected), "rig_breath")
        paint = _button("Skin Weights", "Show which skin follows which bone, blue to red, and paint it", self.win.weights.toggle, "rig_weights", rig.painting())
        paint.setEnabled(rig.on)
        drives = _button("Shape Keys and Drivers…", "Shapes added to the skin, and what moves by itself when something else does", lambda: self.win.show_drivers(rig.name or self.win.selected), "rig_drivers")
        hands.setEnabled(rig.lim is None or any(CT.has_hand(rig.lim, s) for s in "lr"))
        self._row(head, hands)
        self._row(breath, paint)
        self._row(drives)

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
        self.joints.fill(self._joint_rows(obj), rig.part, shut=[j for j in rig.info if CT.bare(j)[1] in ("wrist", "hand")])
        self.lay.addWidget(self.joints)
        self.joints.show()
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
        only = _button("Isolate Selected Part", f"Hide every control but those of: {(mine or 'the picked joint').lower()}",
                       lambda: self._setup(hidden=[g for g in groups if g != mine]), "rig_solo")
        only.setEnabled(mine is not None and len(groups) > 1)
        every_ = _button("Show All", "Show every control again", lambda: self._setup(hidden=[], solo=""), "rig_show_all")
        every_.setEnabled(bool(hidden or obj.get("rig", {}).get("solo")))
        self._row(only, every_)
        own = _button("My Groups", "Groups of controls of your own, to show, hide or work on alone", None, "rig_my_groups")
        menu = QMenu(own)
        menu.aboutToShow.connect(lambda: self.fill_groups(menu))
        own.setMenu(menu)
        self._row(own)

    def fill_groups(self, menu: QMenu) -> None:
        """The animator's own groups: whether the picked control is in each, a new one, and taking one apart."""
        rig = self.win.rig
        joint, mine = rig.joint_of(rig.part) if rig.part else None, self._thing()[1].get("rig", {}).get("groups", {})
        menu.clear()
        for g, js in mine.items():
            a = menu.addAction(g)
            a.setCheckable(True)
            a.setChecked(joint in js)
            a.setEnabled(joint is not None)
            a.setToolTip(f"Whether the picked control is in {g}")
            a.triggered.connect(lambda on, g=g, js=js: self._setup(groups={g: [*js, joint] if on else [j for j in js if j != joint]}))
        if mine:
            menu.addSeparator()
        new = menu.addAction("New Group from the Picked Control…")
        new.setEnabled(joint is not None)
        new.triggered.connect(lambda: self.new_group(joint or ""))
        for word, run in (("Work on Only", lambda g: self._setup(solo=g)), ("Take Apart", self._ungroup)):
            m = menu.addMenu(word)
            m.setEnabled(bool(mine))
            for g in mine:
                m.addAction(g).triggered.connect(lambda _on=False, g=g, run=run: run(g))

    def new_group(self, joint: str) -> None:
        from .stage.dialogs import ask_name

        taken = {*CT.GROUPS, *self._thing()[1].get("rig", {}).get("groups", {})}
        name = ask_name(self, "New Group", "Name", next(n for n in ("Group", *(f"Group {i}" for i in range(2, 999))) if n not in taken), "Make")
        if name and name.strip() in taken:
            self.win.notice(f"There is a group {name.strip()} already", 4000)
        elif name and name.strip():
            self._setup(groups={name.strip(): [joint]})

    def _ungroup(self, g: str) -> None:
        hidden = self._thing()[1].get("rig", {}).get("hidden", ())
        self._setup(groups={g: []}, hidden=[x for x in hidden if x != g])

    def _joint_rows(self, obj: dict) -> list[Row]:
        """The body's joints, each under the one it hangs from: from the hips up and out."""
        rig = self.win.rig
        up, locks = dict(rig.bones_all), obj.get("rig", {}).get("locks", {})
        kids: dict[str | None, list[str]] = {}
        held = obj.get("rig", {}).get("constraints", {})
        for j in rig.info:
            kids.setdefault(up.get(j), []).append(j)
        out: list[Row] = []

        def add(j: str, parent: str | None) -> None:
            limb = next((k for k, js in rig.limbs.items() if j == js[-1]), None)
            mark = "" if limb is None else "IK" if rig.led[limb] >= 0.999 else "FK" if rig.led[limb] <= 0.001 else f"{round(100 * rig.led[limb])}% IK"
            if any(not x.get("mute") for x in held.get(j, ())):
                mark = f"{mark} constrained".strip()
            if locks.get(j):
                mark = f"{mark} locked".strip()
            out.append(Row(j, rig.info[j].label, parent, side_token(j), j not in rig.controls, mark))
            for k in kids.get(j, ()):
                add(k, j)

        for j in kids.get(None, ()):
            add(j, None)
        return out

    def _joint_menu(self, joint: str, at) -> None:
        self.win.menus.pose_joint(joint, at)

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
        own = rig.info.get(rig.part)
        self.lay.addWidget(section_head(own.label if own is not None else "Joint"))
        if own is None:
            self.lay.addWidget(_faint("Click a control on the body, a dot or a name above. A second click on the body holds that joint in place."))
            return
        card = CT.on_card(lim, own.turns)
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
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
        shape, colour = _combo("rig_look_shape", "The control's shape"), _combo("rig_look_colour", "The control's color")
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
        b = RealSpinBox()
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
        rig, side = self.win.rig, self._side()
        own = rig.info.get(rig.part)
        if own is None or not own.group.endswith(("hand", "arm")) or not CT.has_hand(rig.lim, side):
            return
        self._row(_button(f"{CT.SIDES[side]} hand…", "The hand window: dots on every knuckle, sliders and ready shapes", lambda: self.win.show_hand(side), "rig_this_hand"))

    def _foot(self) -> None:
        rig, lim, side = self.win.rig, self.win.rig.lim, self._side()
        own = rig.info.get(rig.part)
        if own is None or not own.group.endswith("leg") or not CT.has_foot(lim, side):
            return
        self.lay.addWidget(section_head(f"{CT.SIDES[side]} Foot"))
        s = self._slider("foot_roll", "Rolls the foot from heel to toe", *CT.ROLL, lambda q, v: CT.set_roll(lim, q, side, v))
        self._row(QLabel("Heel"), s, QLabel("Toes"), NumberBox(s, words=lambda x: f"{x}°"), stretch=False)

    def _choice(self, words: dict, now: str, name: str, run) -> None:
        row = []
        for key, (word, tip) in words.items():
            b = _button(word, tip, lambda _on, key=key: run(key), f"rig_{name}_{key}", key == now)
            row.append(b)
        self._row(*row)

    def _leads(self, obj: dict) -> None:
        """What leads the arm or leg in hand, how much, and what its hand goes along with."""
        rig = self.win.rig
        own = rig.info.get(rig.part)
        limb = rig.limb_of(rig.part) or (rig.limb_of(own.turns) if own else None)
        if limb is None:
            return
        word, end = RS.limb_word(limb, rig.limbs), "hand" if limb.endswith("arm") else "foot"
        led = rig.led[limb]
        self.lay.addWidget(section_head(f"{word.capitalize()} IK/FK"))
        self._choice({k: (w.format(end=end), tip.format(end=end)) for k, (w, tip) in LEAD_WORDS.items()}, led, "lead", lambda v: rig.lead(limb, v))
        tip = f"How much of each from here on: 0 its joints (FK), 100 its {end} (IK)"
        s = QSlider(Qt.Orientation.Horizontal)
        s.setObjectName("rig_lead_blend")
        s.setRange(0, 100)
        s.setValue(round(100 * led))
        s.setToolTip(tip)
        s.setAccessibleName(tip)
        s.sliderReleased.connect(lambda: rig.lead(limb, s.value() / 100.0))
        s.valueChanged.connect(lambda v: None if s.isSliderDown() else rig.lead(limb, v / 100.0))
        ease = _button("Blend In", "Go there gradually from the key before, instead of at this frame", lambda: rig.lead(limb, rig.led[limb], ease=True), "rig_lead_ease")
        self._row(QLabel("FK"), s, QLabel("IK"), NumberBox(s, words=lambda x: f"{x}%"), ease, stretch=False)
        self._stretch(obj, limb)
        if led <= 0.0:
            return
        follows = _combo("rig_follows", f"What the {end} of the {word} goes along with, from this frame on")
        for key, word in self.followed(limb).items():
            follows.addItem(word, key)
        follows.setCurrentIndex(max(0, follows.findData(rig.follows[limb])))
        follows.activated.connect(lambda _i: rig.lead(limb, follows=follows.currentData()))
        self._row(QLabel("Child Of"), follows, stretch=False)

    def _stretch(self, obj: dict, limb: str) -> None:
        """Arms and legs that become longer than they are, for a cartoon or a creature: off, as bodies are, until it is asked for."""
        from ..character import constraints as CO

        most = float(obj.get("rig", {}).get("limbs", {}).get(limb, {}).get("stretch", 1.0))
        send = lambda **kw: self.win._graph_edit("limb_ik", name=self.win.rig.name, limb=limb, frame=float(self.win.slider.value()), **kw)  # noqa: E731
        may = QCheckBox("Stretch")
        may.setObjectName("rig_stretch")
        may.setAccessibleName("Stretch")
        may.setToolTip("Longer than it is when its hand or foot is led out of reach. Real arms and legs don't: leave this off for them")
        may.setChecked(most > 1.0)
        may.clicked.connect(lambda on: send(stretch=2.0 if on else 1.0))
        row = [may]
        if most > 1.0:
            for name, tip, v, key in (("rig_stretch_most", "How many times its length it may become", most, "stretch"),
                                      ("rig_stretch_now", "How many times its length it is, keyed at this frame",
                                       CO.stretch_at(self.win.engine.scene.find(self.win.rig.name), limb, float(self.win.slider.value()) * self._per_frame()), "length")):  # fmt: skip
                b = self._number(name, tip, lambda v, key=key: send(**{key: v}))
                b.setSuffix(" ×")
                b.setSingleStep(0.1)
                with QSignalBlocker(b):
                    b.setRange(1.0 if key == "stretch" else 0.1, 10.0 if key == "stretch" else most)
                    b.setDecimals(2)
                    b.setValue(v)
                b.setPrefix("up to " if key == "stretch" else "now ")
                b.setFixedWidth(92)
                row.append(b)
        self._row(*row)

    def followed(self, limb: str) -> dict[str, str]:
        """What a hand or foot can go along with here, in words."""
        rig, scene = self.win.rig, self.win.engine.scene
        out = {k: w for k, w in FOLLOWS.items() if k == "world" or k in rig.lim.sk.joints}
        for other, js in rig.limbs.items():
            if other != limb and other[2:] == limb[2:]:
                out[js[-1]] = f"The other {'hand' if limb.endswith('arm') else 'foot'}"
        from ..core import scene_objects as SO

        if scene.graph is not None:
            out |= {f"object:{k}": SO.label(scene.graph, k) for k in SO.records(scene.graph) if k != rig.name}
        now = rig.follows.get(limb, "world")
        return out if now in out else {**out, now: CT.label(now) if not now.startswith("object:") else now[7:]}

    def _whole(self) -> None:
        """Where the ring on the ground has the whole person."""
        rig = self.win.rig
        self.lay.addWidget(section_head("Whole Character"))
        self.lay.addWidget(_faint("Drag the ring on the ground: its arrows slide them, the ring turns them, the arrow beside it lifts them."))
        boxes = []
        for i, (key, word) in enumerate((("x", "X "), ("y", "Y "), ("z", "Z "), ("turn", "Turn "))):
            b = self._number(f"rig_whole_{key}", f"The whole person: {'turn' if key == 'turn' else key}", None)
            b.setRange(-1e4, 1e4)
            b.setPrefix(word)
            b.setSuffix("°" if key == "turn" else " m")
            b.setDecimals(1 if key == "turn" else 3)
            b.setFixedWidth(92)
            b.setValue(float(rig.root4[i]))
            b.valueChanged.connect(lambda v, key=key: rig.carry_to(**{key: float(v)}))
            boxes.append(b)
        self._row(*boxes[:3])
        self._row(boxes[3])

    def _per_frame(self) -> float:
        c = self.win.engine.scene.find(self.win.rig.name)
        return float(c.fps) / float(self.win.engine.scene.settings.fps) if c is not None else 1.0

    def _constraints(self) -> None:
        """What the picked bone follows, points at or keeps to, on top of its keys."""
        rig = self.win.rig
        joint = rig.joint_of(rig.part) if rig.part else None
        if joint is not None and joint in rig.lim.sk.joints:
            self.lay.addWidget(section_head("Constraints"))
            bone_panel.section(self.win, joint, self.lay)
            self._in_chain(joint)
            bone_panel.made(self.win, joint, self.lay)

    def _in_chain(self, joint: str) -> None:
        """How this bone gives way in an Inverse Kinematics constraint's chain, while there is one."""
        obj = self._thing()[1].get("rig", {})
        if not any(x["type"] == "ik" for cs in obj.get("constraints", {}).values() for x in cs):
            return
        now = {"stiffness": 0.0, "stretch": 0.0, "limits": True, **obj.get("ik", {}).get(joint, {})}

        def put(**what) -> None:
            new = {**now, **what}
            if new != now:
                self._setup(ik={joint: {k: v for k, v in new.items() if v != (k == "limits")}})

        row = [QLabel("In an IK Chain")]
        for k, word, tip, most in (("stiffness", "Stiff ", "How little it turns beside the other bones of the chain", 0.99), ("stretch", "Stretch ", "How much longer it may become to reach", 1.0)):
            b = self._number(f"rig_ik_{k}", tip, None)
            b.setRange(0.0, most)
            b.setDecimals(2)
            b.setSingleStep(0.05)
            b.setPrefix(word)
            b.setSuffix("")
            b.setValue(float(now[k]))
            b.editingFinished.connect(lambda k=k, b=b: put(**{k: round(b.value(), 2)}))
            row.append(b)
        keeps = _button("Limits", "It stays within what the joint can do", lambda on: put(limits=on), "rig_ik_limits", bool(now["limits"]))
        self._row(*row, keeps)

    def _limits(self, obj: dict) -> None:
        self.lay.addWidget(section_head("Joint Limits"))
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
