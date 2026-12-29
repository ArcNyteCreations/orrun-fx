# SPDX-License-Identifier: GPL-3.0-or-later
"""The Person page of the sidebar (docs/plans/person-page.md): make someone, dress them, and tell them what to do.

Every control is one people command (docs/PEOPLE.md, docs/MOTIONS.md), so it is one undo step and an agent can do the same. What
the page shows is read back from the scene after each command; a refusal is shown in the command's own words."""

from __future__ import annotations

from typing import Any

import numpy as np

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QFontMetrics, QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QStyle,
    QStyleOptionTab,
    QStylePainter,
    QTabBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..character.acting_commands import ACT_EDITS
from ..character.dressing import DRESS_EDITS
from ..character.perform import PERFORM_COMMANDS, PERFORM_READS
from .slider_field import NumberBox
from .theme import TOKENS
from ..core.params import choice_name
from .widgets import PropPanel, colour_dialog
from .widgets import RealSpinBox

OUTFIT_FILE = ".outfit.json"  # cloth/outfit_file.py SUFFIX
PERSON_EDITS = tuple(dict.fromkeys((*(n for n in PERFORM_COMMANDS if n not in PERFORM_READS), *ACT_EDITS, *DRESS_EDITS, "dress", "fit_outfit", "take_off_outfit", "load_outfit")))
NEW = "New person…"
TICKS = 1000  # of a slider
GROUND = 0.15  # metres: a click no higher than this over where they stand is a place to walk to, not a thing
KINDS = {"standing": "Standing", "hands": "Hands", "work": "Work", "feelings": "Feelings", "sitting": "Sitting", "fight": "Fight",
         "going": "Walking and Running"}  # fmt: skip
HAIR = (("length", "Length", "How long, by the style's own measure"), ("fringe", "Fringe", "None to cut from deep behind the hairline"),
        ("part", "Parting", "Where it is: left, middle, right"), ("wave", "Wave", "Straight to wavy"),
        ("curl", "Curl", "None to tightly coiled"), ("volume", "Volume", "How far it stands off the head"))  # fmt: skip
ARMOR_PICKS = (("style", "Style", "The kind of helm"), ("emblem", "Emblem", "Raised on the breast, in the border's metal"), ("metal", "Metal", "Of the plates"), ("finish", "Finish", "Polished, satin, hammered or worn"),
               ("trim", "Border", "A raised border in another metal"), ("leather", "Leather", "Of the straps and gloves"),
               ("edge", "Edge", "Plain, rolled over a wire, or roped"))  # fmt: skip
ARMOR_NUMBERS = {
    "size": ("Size", "How large it is"), "points": ("Points", "Round to sharply pointed outlines"), "keel": ("Keel", "A ridge down the middle"),
    "flutes": ("Flutes", "How many grooves fan over it"), "trim_width": ("Border width", "In millimeters"), "edge_size": ("Edge size", "In millimeters"),
    "thickness": ("Thickness", "In millimeters"), "clearance": ("Clearance", "Between the plate and what is under it"), "rivets": ("Rivets", "None to many"),
    "lames": ("Lames", "How many sliding plates"), "wing": ("Wing", "How far the plate spreads at the joint's side"),
    "dome": ("Dome", "Flat to bulging"), "guard": ("Neck guard", "A plate standing up by the neck"), "spikes": ("Spikes", "How many"), "visor": ("Visor", "Shut to open"),
    "beak": ("Beak", "How far the visor juts out"), "tail": ("Tail", "How far it covers the neck"), "crest": ("Crest", "Its height"),
    "horns": ("Horns", "Their length"), "wings": ("Wings", "Their size"), "height": ("Collar", "How high the collar stands"),
    "mantle": ("Mantle", "How far it spreads over the shoulders"), "waist": ("Waist", "How narrow the waist is drawn"),
    "belly": ("Belly", "How far it rounds out in front"), "emblem_size": ("Emblem size", "How large it is"), "length": ("Length", "How far down it goes"), "flare": ("Flare", "How far its end opens"),
    "cuff": ("Cuff", "How far up the arm it goes"), "fingers": ("Fingers", "1: plates on the fingers; 0: leather glove"),
    "wrap": ("Wrap", "Front only to all round"), "toe": ("Toe", "Round to long and pointed")}  # fmt: skip
HIDE_NUMBERS = {"size": "Size", "height": "Height", "tilt": "Tilt", "gap": "Gap", "cover": "Cover", "even": "Even", "small_edge": "Rim Size", "edge": "Rim Band",
                "from": "From", "to": "To", "width": "Width"}  # fmt: skip
HIDE_WHOLE = {"vivid": "Vivid", "agate": "Bands", "band": "Band Width", "gloss": "Gloss", "clear": "Clear", "corner": "Corners", "full": "Flat Top", "rough": "Worn", "mixed": "Mixed"}
HIDE_MARBLE = {"amount": "Marble", "veins": "Veins", "vein_places": "Vein Cover", "scale": "Vein Size", "grooves": "Grooves", "clear": "Clear", "eyes": "Eye Color", "eye_size": "Eye Reach", "ember": "Eye Glow"}
PLACES = {"character_walk_to": "to walk to", "character_sit_on": "to sit on", "character_turn_to": "to turn to", "character_look_at": "to look at"}


def _faint(text: str = "") -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("faint")
    lab.setWordWrap(True)
    return lab


def words(name: str) -> str:
    """A shelf name as the lists show it: pick_up reads "Pick Up"."""
    return choice_name(name)


def chip(rgb) -> QIcon:
    pm = QPixmap(14, 14)
    pm.fill(QColor.fromRgbF(*(min(max(float(c), 0.0), 1.0) for c in rgb)))
    return QIcon(pm)


class SidebarTabs(QTabBar):
    """Up to seven tabs in the sidebar's width: smaller letters and little air, or the last ones would lie outside it."""

    def tabSizeHint(self, i: int) -> QSize:
        f = self.font()
        return QSize(QFontMetrics(f).horizontalAdvance(self.tabText(i)) + 9, super().tabSizeHint(i).height())

    def minimumTabSizeHint(self, i: int) -> QSize:  # a wide font: the tabs share the room there is
        h = self.tabSizeHint(i)
        return QSize(max(h.width() // 3, min(h.width(), 28)), h.height())

    def paintEvent(self, _e) -> None:  # the style keeps more air round a label than there is, and cut the words
        p = QStylePainter(self)
        for i in range(self.count()):
            opt = QStyleOptionTab()
            self.initStyleOption(opt, i)
            p.drawControl(QStyle.ControlElement.CE_TabBarTabShape, opt)
            f, room = self.font(), self.tabRect(i).width() - 4
            if (need := QFontMetrics(f).horizontalAdvance(self.tabText(i))) > room:
                f.setStretch(max(100 * room // need, 50))  # narrower letters instead of a cut word
            p.setFont(f)
            p.setPen(QColor(TOKENS["text.hi" if i == self.currentIndex() else "text.dim"]))
            p.setOpacity(1.0 if self.isTabEnabled(i) else 0.4)
            p.drawText(self.tabRect(i), Qt.AlignmentFlag.AlignCenter, self.tabText(i))
            p.setOpacity(1.0)


class PersonPanel(QWidget):
    """``window``: the main window (``engine``, ``send``, ``viewport``, ``slider``, ``notice``, ``select``)."""

    def __init__(self, window):
        super().__init__(window)
        self.win = window
        self.setObjectName("personPanel")
        self.name: str | None = None  # the person worked on; None: a new one
        self.busy = ""  # the command being worked on
        self.busy_word = ""
        self.busy_who: str | None = None  # who it is for (None: someone new); another person may be picked meanwhile
        self.asked: str | None = None  # the direction that waits for a click in the view
        self._loading = False
        self._filled = False
        self._shown: tuple = ()
        self._pieces: dict[str, tuple[QCheckBox, QPushButton, QComboBox]] = {}
        self._was: dict[str, Any] = {}  # the body as it is
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 4, 8, 4)
        outer.setSpacing(8)
        self.who = QComboBox()
        self.who.setObjectName("personWho")
        self.who.setAccessibleName("Person")
        self.who.setToolTip("Who this page is about; a click on someone in the view picks them too")
        self.who.activated.connect(lambda _i: self.pick(self.who.currentData()))
        outer.addWidget(self.who)
        self.note = _faint()
        self.note.setObjectName("personNote")
        outer.addWidget(self.note)
        self.stop_btn = self._button("Stop Fitting", "personStopFit", "The outfit stays as it was", lambda: self.win.engine.cancel_fit())
        self.stop_btn.hide()
        outer.addWidget(self.stop_btn)
        self.tabs = QTabWidget()
        bar = SidebarTabs()
        bar.setStyleSheet("font-size: 12px;")
        self.tabs.setTabBar(bar)
        self.tabs.setObjectName("personTabs")
        self.tabs.setUsesScrollButtons(False)
        self.tabs.tabBar().setExpanding(True)
        outer.addWidget(self.tabs, 1)
        for word, page in (("Body", self._body()), ("Face", self._face()), ("Hair", self._hair()), ("Clothes", self._clothes()), ("Armor", self._armor()),
                           ("Stones", self._hide()), ("Animation", self._moves())):
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            page.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            scroll.setWidget(page)
            self.tabs.addTab(scroll, word)

    # -- building -------------------------------------------------------------------------------------------------
    @staticmethod
    def _page() -> tuple[QWidget, QVBoxLayout]:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 8, 4, 8)
        v.setSpacing(8)
        return w, v

    @staticmethod
    def _grid() -> QGridLayout:
        g = QGridLayout()
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(4)
        g.setColumnStretch(1, 1)
        return g

    def _button(self, text: str, name: str, tip: str, run, primary: bool = False) -> QPushButton:
        b = QPushButton(text)
        b.setObjectName("primary" if primary else name)
        b.setAccessibleName(text)
        b.setToolTip(tip)
        b.clicked.connect(lambda _=False: run())
        return b

    def _row(self, grid: QGridLayout, text: str, w: QWidget, tip: str = "") -> None:
        r = grid.rowCount()
        lab = QLabel(text)
        lab.setObjectName("fieldLabel")
        lab.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        w.setAccessibleName(text)
        w.setToolTip(tip or text)
        grid.addWidget(lab, r, 0)
        grid.addWidget(w, r, 1, 1, 1 if isinstance(w, QSlider) else 2)  # (a slider's number stands beside it)

    @staticmethod
    def _combo(items=()) -> QComboBox:
        c = QComboBox()
        c.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        c.setMinimumContentsLength(8)
        c.setIconSize(QSize(14, 14))
        for x in items:
            c.addItem(words(x), x)
        return c

    def _slider(self, grid: QGridLayout, text: str, tip: str, lo: float, hi: float, sent=None) -> tuple[QSlider, NumberBox]:
        s = QSlider(Qt.Orientation.Horizontal)
        s.setObjectName("shape")
        s.setRange(0, TICKS)
        s.setSingleStep(TICKS // 100)
        s.setPageStep(TICKS // 10)
        s.setProperty("lo", lo)
        s.setProperty("hi", hi)
        self._row(grid, text, s, tip)
        val = NumberBox(s, lambda v: (v - lo) / (hi - lo) * TICKS)
        grid.addWidget(val, grid.rowCount() - 1, 2)

        def moved(_v: int) -> None:
            val.setText(self._words(s))
            if sent is not None and not s.isSliderDown() and not self._loading:  # arrow keys, a click on the track
                sent()

        s.valueChanged.connect(moved)
        if sent is not None:
            s.sliderReleased.connect(sent)
        val.setText(self._words(s))
        return s, val

    @staticmethod
    def _value(s: QSlider) -> float:
        lo, hi = float(s.property("lo")), float(s.property("hi"))
        return round(lo + (hi - lo) * s.value() / TICKS, 4)

    @classmethod
    def _words(cls, s: QSlider) -> str:
        """A slider's value beside it; lengths under 10 cm in millimetres, whole numbers as they are."""
        v = cls._value(s)
        if s.property("whole"):
            return f"{round(v)}"
        if float(s.property("hi")) > 90:  # degrees
            return f"{v:.0f}°"
        return f"{v * 1000:.1f} mm" if float(s.property("hi")) < 0.1 else f"{v:.2f}"

    @staticmethod
    def _put(s: QSlider, v: float) -> None:
        lo, hi = float(s.property("lo")), float(s.property("hi"))
        s.setValue(round((v - lo) / (hi - lo) * TICKS))

    def _spin(self, lo: float, hi: float, value: float, step: float, decimals: int, suffix: str = "", zero: str = "") -> QDoubleSpinBox:
        s = RealSpinBox()
        s.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        s.setDecimals(decimals)
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setSuffix(suffix)
        s.setValue(value)
        s.setKeyboardTracking(False)
        if zero:
            s.setSpecialValueText(zero)
        return s

    def _body(self) -> QWidget:
        w, v = self._page()
        self.elsewhere = _faint("This body was not made on this page, so it can't be changed here. Clothes, hair and moves work if it has our skeleton.")
        self.create_btn = self._button("Open Create Workspace", "personCreate", "Body sliders and skins of characters made there", self.open_create)
        v.addWidget(self.elsewhere)
        v.addWidget(self.create_btn)
        self.form = QWidget()
        fv = QVBoxLayout(self.form)
        fv.setContentsMargins(0, 0, 0, 0)
        g = self.form_grid = self._grid()
        person = PropPanel("Person")
        person.body_layout.addLayout(g)
        fv.addWidget(person)
        self.new_name = QLineEdit()
        self.new_name.setMaxLength(40)
        self._row(g, "Name", self.new_name, "What they are called in the object list")
        self.age_name = self._combo()
        self.age_name.activated.connect(lambda _i: self.age.setValue(float(self.age_name.currentData() or self.age.value())))
        self._row(g, "Age Group", self.age_name, "A usual age; the years below can be anything between")
        self.age = self._spin(1, 90, 25, 1, 1, " years")
        self._row(g, "Age", self.age, "1 to 90")
        self.sex = self._combo(("female", "male"))
        self._row(g, "Sex", self.sex)
        self.weight, _ = self._slider(g, "Build", "Thin to heavy; the middle is average", 0, 1)
        self.height_cm = self._spin(0, 230, 0, 1, 0, " cm", "Default")
        self._row(g, "Height", self.height_cm, "At its lowest: what is usual for the age")
        box = PropPanel("Face")
        fg = self._grid()
        self.faces: dict[str, QSlider] = {}
        for k in ("african", "asian", "caucasian"):
            self.faces[k], _ = self._slider(fg, k.capitalize(), "How much of this face is in the blend; all at 0 is an even mix", 0, 1)
        self.tone, _ = self._slider(g, "Skin Tone", "The palest skin to the darkest", 0, 1)
        self.eyes = self._combo(("brown", "hazel", "green", "blue", "grey", "dark"))
        self._row(g, "Eye Color", self.eyes)
        self.ears = QCheckBox("Ears")
        self.ears.setToolTip("Without them the sides of the head are smooth")
        self.ears.toggled.connect(lambda _on: self._body_changed())
        self._row(g, "", self.ears)
        box.body_layout.addLayout(fg)
        fv.addWidget(box)
        v.addWidget(self.form)
        self.look = QCheckBox("Transfer Skin Color")
        self.look.setChecked(True)
        self.look.setToolTip("Without them the body is there in about 15 seconds, in one plain color")
        v.addWidget(self.look)
        self.make_btn = self._button("Add Person", "personMake", "", self.make, primary=True)
        v.addWidget(self.make_btn)
        for s in (self.age, self.height_cm):
            s.valueChanged.connect(lambda _v: self._body_changed())
        for c in (self.sex, self.eyes):
            c.currentIndexChanged.connect(lambda _i: self._body_changed())
        for s in (self.weight, self.tone, *self.faces.values()):
            s.valueChanged.connect(lambda _v: self._body_changed())
        self.look.toggled.connect(lambda _on: self._body_changed())
        self.new_name.textChanged.connect(lambda _t: self._body_changed())
        v.addStretch(1)
        return w

    def _clothes(self) -> QWidget:
        w, v = self._page()
        self.outfits = QListWidget()
        self.outfits.setObjectName("personOutfits")
        self.outfits.setAccessibleName("Outfits")
        self.outfits.setFixedHeight(190)
        self.outfits.itemClicked.connect(lambda it: self._wear(it.data(Qt.ItemDataRole.UserRole)))
        self.outfits.itemActivated.connect(lambda it: self._wear(it.data(Qt.ItemDataRole.UserRole)))
        outfit = PropPanel("Outfit")
        outfit.body_layout.addWidget(self.outfits)
        g = self._grid()
        self.fit = self._combo(("slim", "regular", "loose"))
        self.fit.activated.connect(lambda _i: self.send("character_outfit", "Fitting the clothes", fit=self.fit.currentData()))
        self._row(g, "Fit", self.fit, "How closely all of it sits")
        outfit.body_layout.addLayout(g)
        v.addWidget(outfit)
        self.pieces_box = PropPanel("Pieces")
        self.pieces_grid = QGridLayout()
        self.pieces_grid.setHorizontalSpacing(4)
        self.pieces_grid.setVerticalSpacing(4)
        self.pieces_grid.setColumnStretch(0, 1)
        self.pieces_box.body_layout.addLayout(self.pieces_grid)
        v.addWidget(self.pieces_box)
        sewn = PropPanel("Sewn Outfit")
        self.words = QLineEdit()
        self.words.setObjectName("personOutfitWords")
        self.words.setAccessibleName("Outfit in words")
        self.words.setPlaceholderText("a wool tunic with long sleeves and a belt")
        self.words.setToolTip("Real sewing patterns are cut to this person and sewn on, so the cloth hangs, folds and swings")
        self.words.textChanged.connect(lambda _t: self._show_sewn())
        self.words.returnPressed.connect(self.describe_outfit)
        sewn.body_layout.addWidget(self.words)
        self.describe_btn = self._button("Describe Outfit", "personDescribeOutfit", "Cut and sew what the line above says", self.describe_outfit)
        self.refit_btn = self._button("Fit Outfit", "personFitOutfit", "Sew it on again and take it into the pose the shot starts in",
                                      lambda: self.send("fit_outfit", "Fitting the outfit"))
        self.strip_btn = self._button("Take Off", "personTakeOff", "Remove the sewn outfit", lambda: self.send("take_off_outfit", "Taking it off"))
        self.save_outfit_btn = self._button("Save Outfit…", "personSaveOutfit", "Keep the sewn outfit in a file, for somebody else or another scene", self.save_outfit)
        self.fetch_btn = self._button("Load Outfit…", "personLoadOutfit", "Cut a saved outfit to this person and sew it on", self.load_outfit)
        for b in (self.describe_btn, self.refit_btn, self.strip_btn, self.save_outfit_btn, self.fetch_btn):
            sewn.body_layout.addWidget(b)
        self.arm_room = self._spin(0.0, 300.0, 0.0, 5.0, 0, " mm", "Off")
        self.arm_room.setObjectName("personArmRoom")
        self.arm_room.setAccessibleName("Arm Room")
        self.arm_room.setToolTip("Holds the arms at least this far from the body, so cloth fits between. Set by the clothes; Off: the arms move just as animated")
        self.arm_room.editingFinished.connect(self._arm_room_set)
        self.arm_row = QWidget()
        row = QHBoxLayout(self.arm_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("Arm Room"))
        row.addWidget(self.arm_room, 1)
        sewn.body_layout.addWidget(self.arm_row)
        self.sewn_note = _faint()
        self.sewn_note.setObjectName("personSewnNote")
        sewn.body_layout.addWidget(self.sewn_note)
        v.addWidget(sewn)
        v.addStretch(1)
        return w

    def describe_outfit(self) -> None:
        text = self.words.text().strip()
        if text and self.name is not None and not self.busy:
            self.cancel()
            self.busy, self.busy_word, self.busy_who = "dress", "Cutting the patterns", self.name
            self.win.send("dress", description=text, character=self.name)
            self._show_busy()

    def _arm_room_set(self) -> None:
        c = next((c for c in self.win.engine.scene.characters if c.name == self.name), None)
        mm = self.arm_room.value()
        if c is not None and not self._loading and abs(1e3 * c.arm_room - mm) >= 0.5:
            self.win.send("set_param", name=self.name, param="arm_room", value=round(mm / 1e3, 4))

    def save_outfit(self) -> None:
        if self.name is None or self.busy:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save Outfit", f"{self.name}{OUTFIT_FILE}", f"Outfit (*{OUTFIT_FILE})")
        if path:
            self.win.send("save_outfit", name=self.name, path=path if path.endswith(OUTFIT_FILE) else path + OUTFIT_FILE)

    def load_outfit(self) -> None:
        if self.name is None or self.busy:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Load Outfit", "", f"Outfit (*{OUTFIT_FILE})")
        if path and self.name is not None:
            self.cancel()
            self.busy, self.busy_word, self.busy_who = "load_outfit", "Cutting the patterns", self.name
            self.win.send("load_outfit", path=path, character=self.name)
            self._show_busy()

    def _show_sewn(self) -> None:
        from ..cloth.worn import record_of, state

        scene = self.win.engine.scene
        r = record_of(scene, self.name) if self.name is not None else None
        self.describe_btn.setEnabled(bool(self.words.text().strip()))
        self.refit_btn.setVisible(r is not None)
        self.strip_btn.setVisible(r is not None)
        self.save_outfit_btn.setVisible(r is not None)
        self.arm_row.setVisible(r is not None)
        if r is not None and not self.arm_room.hasFocus():
            self.arm_room.blockSignals(True)
            self.arm_room.setValue(1e3 * next((c.arm_room for c in scene.characters if c.name == self.name), 0.0))
            self.arm_room.blockSignals(False)
        text = "Nothing sewn yet."
        if r is not None:
            pieces = ", ".join(words(p.removeprefix(f"{r['name']}_")).lower() for p in r["pieces"])
            text = {"fitted": f"Wears {pieces}, fitted to how the shot starts.",
                    "pose": f"Wears {pieces}. The shot starts in another pose now: press Fit Outfit.",
                    "new": f"Wears {pieces}. Not sewn on since it was cut: press Fit Outfit."}[state(scene, r)]
        self.sewn_note.setText(text)

    def progress(self, done: int, message: str) -> None:
        """How far a fitting is."""
        if self.busy == "fit_outfit" and message:
            self.note.setText(f"Fitting the outfit: {message}, {done} %")

    def _armor(self) -> QWidget:
        from ..character import armor as A

        w, v = self._page()
        self.armors = QListWidget()
        self.armors.setObjectName("personArmors")
        self.armors.setAccessibleName("Armors")
        self.armors.setFixedHeight(170)
        self.armors.itemClicked.connect(lambda it: self._arm(it.data(Qt.ItemDataRole.UserRole)))
        self.armors.itemActivated.connect(lambda it: self._arm(it.data(Qt.ItemDataRole.UserRole)))
        shelf = PropPanel("Armor Set")
        shelf.body_layout.addWidget(self.armors)
        v.addWidget(shelf)
        self.armor_box = PropPanel("Shape and Material")
        g = self._grid()
        self.armor_part = self._combo()
        self.armor_part.setObjectName("armorPart")
        self.armor_part.activated.connect(lambda _i: self.reload())
        self._row(g, "Piece", self.armor_part, "What the settings below go over: every piece, a pair, or one side")
        self.armor_on = QCheckBox("Enabled")
        self.armor_on.setToolTip("Off leaves this piece out")
        self.armor_on.toggled.connect(self._armor_off)
        g.addWidget(self.armor_on, g.rowCount(), 1)
        self.armor_pick: dict[str, QComboBox] = {}
        self.armor_rows: dict[str, list[QWidget]] = {}

        def rowed(k: str, make) -> None:
            r = g.rowCount()
            make()
            self.armor_rows[k] = [x for i in range(g.columnCount()) if (it := g.itemAtPosition(r, i)) is not None and (x := it.widget()) is not None]

        for k, text, tip in ARMOR_PICKS:
            self.armor_pick[k] = c = self._combo()
            c.activated.connect(lambda _i, k=k, c=c: self._armor_set(k, c.currentData()))
            rowed(k, lambda c=c, text=text, tip=tip: self._row(g, text, c, tip))
        self.armor_num: dict[str, QSlider] = {}
        self.armor_val: dict[str, NumberBox] = {}
        self._armor_worn: list[dict] = []  # the settings of the pieces shown
        for k, (text, tip) in ARMOR_NUMBERS.items():
            lo, hi = A.LIMITS.get(k, (1, 7))

            def make(k=k, text=text, tip=tip, lo=lo, hi=hi) -> None:
                self.armor_num[k], self.armor_val[k] = self._slider(g, text, tip, lo, hi, lambda: self._armor_number(k))
                self.armor_num[k].setProperty("whole", k in A.WHOLE)

            rowed(k, make)
        self.armor_box.body_layout.addLayout(g)
        v.addWidget(self.armor_box)
        self.arms_out = QCheckBox("Offset Arms from Armor")
        self.arms_out.setToolTip("Holds the arms out as far as the breastplate and shoulders need; off, they hang as animated")
        self.arms_out.toggled.connect(lambda on: self._loading or self.send("character_armor", "Moving the arms", arms_out=on))
        self.armor_box.body_layout.addWidget(self.arms_out)
        self.armor_copy = self._button("Convert Plates to Objects", "personArmorCopy", "Each piece as an object of its own, to change by hand or hang up", self._armor_copy)
        self.armor_box.body_layout.addWidget(self.armor_copy)
        v.addStretch(1)
        return w

    def _hide(self) -> QWidget:
        """Stones on the skin and marble in it (docs/PATTERNS.md)."""
        from ..character import hide as H

        w, v = self._page()
        g = self._grid()
        self.hide_pattern = self._combo()
        self.hide_pattern.setObjectName("hidePattern")
        self.hide_pattern.activated.connect(lambda _i: self._hide_wear())
        self._row(g, "Pattern", self.hide_pattern, "Which stones grow on the skin")
        stones = PropPanel("Pattern")
        stones.body_layout.addLayout(g)
        v.addWidget(stones)
        stones.body_layout.addWidget(self._button("Import Pattern…", "hideImport", "Read a pattern from a picture", lambda: self.win.show_import_pattern()))
        self.hide_box = PropPanel("Region")
        g = self._grid()
        self.hide_area = self._combo(["all", *H.AREAS])
        self.hide_area.setObjectName("hideArea")
        self.hide_area.activated.connect(lambda _i: self.reload())
        self._row(g, "Area", self.hide_area, "What the settings below go over: every area, or one")
        self.hide_on = QCheckBox("Enabled")
        self.hide_on.toggled.connect(self._hide_area_on)
        g.addWidget(self.hide_on, g.rowCount(), 1)
        self.hide_side = self._combo(H.SIDES)
        self.hide_side.setObjectName("hideSide")
        self.hide_side.activated.connect(lambda _i: self._hide_set("side", self.hide_side.currentData()))
        self.hide_rows: dict[str, list[QWidget]] = {}
        self.hide_num: dict[str, QSlider] = {}

        def rowed(k: str, make) -> None:
            r = g.rowCount()
            make()
            self.hide_rows[k] = [x for i in range(g.columnCount()) if (it := g.itemAtPosition(r, i)) is not None and (x := it.widget()) is not None]

        rowed("side", lambda: self._row(g, "Side", self.hide_side, "One side of the body, or both"))
        for k, text in HIDE_NUMBERS.items():
            usual, lo, hi, tip = H.ALL.get(k) or H.area_table("forearms")[k]

            def make(k=k, text=text, tip=tip, lo=lo, hi=hi) -> None:
                self.hide_num[k], _ = self._slider(g, text, tip, lo, hi, lambda: self._hide_set(k, self._value(self.hide_num[k])))

            rowed(k, make)
        self.hide_box.body_layout.addLayout(g)
        v.addWidget(self.hide_box)
        self.hide_stone_box = PropPanel("Stone")
        g = self._grid()
        self.hide_whole: dict[str, QSlider] = {}
        for k, text in HIDE_WHOLE.items():
            _usual, lo, hi, tip = H.WHOLE[k]
            self.hide_whole[k], _ = self._slider(g, text, tip, lo, hi, lambda k=k: self._hide_send("Changing the stones", whole={k: self._value(self.hide_whole[k])}))
        self.hide_stone_box.body_layout.addLayout(g)
        v.addWidget(self.hide_stone_box)
        marble = PropPanel("Marble Skin")
        g = self._grid()
        self.hide_marble: dict[str, QSlider] = {}
        for k, text in HIDE_MARBLE.items():
            _usual, lo, hi, tip = H.MARBLE[k]
            self.hide_marble[k], _ = self._slider(g, text, tip, lo, hi, lambda k=k: self._hide_send("Changing the marble", marble={k: self._value(self.hide_marble[k])}))
        marble.body_layout.addLayout(g)
        v.addWidget(marble)
        v.addStretch(1)
        return w

    def _hair(self) -> QWidget:
        w, v = self._page()
        g = self._grid()
        self.style_ = self._combo()
        self.style_.activated.connect(lambda _i: self.send("character_hair", "Growing the hair", style=self.style_.currentData()))
        self._row(g, "Style", self.style_, "Another style starts from its own usual settings")
        self.hair_colour = self._combo()
        self.hair_colour.activated.connect(lambda _i: self._colour_hair())
        self._row(g, "Color", self.hair_colour, "Of the hair, the brows and a beard")
        self.hair: dict[str, QSlider] = {}
        for k, text, tip in HAIR:
            lo, hi = {"part": (-1.0, 1.0), "volume": (0.2, 3.0), "length": (0.2, 4.0)}.get(k, (0.0, 1.0))
            self.hair[k], _ = self._slider(g, text, tip, lo, hi, lambda k=k: self._hair_set(k))
        hair = PropPanel("Hair")
        hair.body_layout.addLayout(g)
        v.addWidget(hair)
        box = PropPanel("Facial Hair")
        fg = self._grid()
        self.beard = self._combo()
        self.beard.activated.connect(lambda _i: self.send("character_facial_hair", "Growing the beard", beard=self.beard.currentData()))
        self._row(fg, "Beard", self.beard)
        self.beard_length, _ = self._slider(fg, "Length", "Times the beard's usual length", 0.3, 2.0, self._beard_set)
        self.brows = self._combo()
        self.brows.activated.connect(lambda _i: self.send("character_facial_hair", "Shaping the brows", brows=self.brows.currentData()))
        self._row(fg, "Brows", self.brows)
        box.body_layout.addLayout(fg)
        self.beard_note = _faint()
        box.body_layout.addWidget(self.beard_note)
        v.addWidget(box)
        v.addStretch(1)
        return w

    def _moves(self) -> QWidget:
        w, v = self._page()
        g = self._grid()
        self.start = QComboBox()
        self.start.addItem("After Last Action", "after")
        self.start.addItem("At Current Frame", "playhead")
        self._row(g, "Start", self.start, "At the playhead, what they did from there on is replaced")
        when = PropPanel("Timing")
        when.body_layout.addLayout(g)
        v.addWidget(when)

        box = PropPanel("Walk To")
        tg = self._grid()
        self.target = self._combo()
        self._row(tg, "Location", self.target, "Click it in the view, or name an object or a person")
        self.gait = self._combo()
        self._row(tg, "Gait", self.gait, "How they go, to walk there and to reach a seat")
        self.sit_for = self._spin(0, 3600, 2, 0.5, 1, " s")
        self._row(tg, "Sit Duration", self.sit_for)
        box.body_layout.addLayout(tg)
        bg = QGridLayout()
        self.go: dict[str, QPushButton] = {}
        for i, (cmd, text, tip) in enumerate((
                ("character_walk_to", "Walk To", "Walks to the place or up to the thing, and stops exactly there"),
                ("character_sit_on", "Sit On", "Goes to the seat, turns round and sits down"),
                ("character_turn_to", "Turn To", "Turns on the spot with small steps"),
                ("character_look_at", "Look At", "From the playhead: eyes first, then the head"))):  # fmt: skip
            b = self._button(text, f"personGo_{cmd}", tip, lambda cmd=cmd: self.direct(cmd))
            b.setCheckable(True)
            self.go[cmd] = b
            bg.addWidget(b, i // 2, i % 2)
        self.up_btn = self._button("Stand Up", "personStandUp", "Gets up from the seat", lambda: self.act("character_stand_up", "Standing up"))
        bg.addWidget(self.up_btn, 2, 0, 1, 2)
        box.body_layout.addLayout(bg)
        v.addWidget(box)

        box = PropPanel("Motions")
        row = QHBoxLayout()
        self.kind = self._combo()
        self.kind.setAccessibleName("Category")
        self.kind.setToolTip("Only motions of this kind")
        self.kind.currentIndexChanged.connect(lambda _i: self._filter())
        self.finder = QLineEdit()
        self.finder.setPlaceholderText("Find")
        self.finder.setAccessibleName("Search Motions")
        self.finder.setClearButtonEnabled(True)
        self.finder.textChanged.connect(lambda _t: self._filter())
        row.addWidget(self.kind, 1)
        row.addWidget(self.finder, 1)
        box.body_layout.addLayout(row)
        self.motions = QListWidget()
        self.motions.setObjectName("personMotions")
        self.motions.setAccessibleName("Motions")
        self.motions.setMinimumHeight(170)
        self.motions.currentItemChanged.connect(lambda *_: self._motion_picked())
        self.motions.itemActivated.connect(lambda _it: self.play())
        box.body_layout.addWidget(self.motions)
        self.motion_note = _faint()
        box.body_layout.addWidget(self.motion_note)
        mg = self._grid()
        self.seconds = self._spin(0, 3600, 0, 0.5, 1, " s", "All of it once")
        self._row(mg, "Duration", self.seconds, "A motion that repeats goes on as long as this; another stops here")
        self.speed = self._spin(0.25, 4, 1, 0.05, 2, " ×")
        self._row(mg, "Speed", self.speed)
        box.body_layout.addLayout(mg)
        row = QHBoxLayout()
        self.mirror = QCheckBox("Mirrored")
        self.mirror.setToolTip("Left for right")
        self.in_place = QCheckBox("In Place")
        self.in_place.setToolTip("Walks and runs without getting anywhere")
        row.addWidget(self.mirror)
        row.addWidget(self.in_place)
        row.addStretch(1)
        box.body_layout.addLayout(row)
        self.do_btn = self._button("Apply Motion", "personPlay", "They do the picked motion (or double-click it)", self.play)
        box.body_layout.addWidget(self.do_btn)
        v.addWidget(box)

        box = PropPanel("Poses")
        pg = self._grid()
        self.pose = self._combo()
        self._row(pg, "Pose", self.pose)
        self.part = self._combo(("whole", "upper", "lower"))
        for i, text in enumerate(("Whole Body", "Upper Body", "Lower Body")):
            self.part.setItemText(i, text)
        self._row(pg, "Mask", self.part, "The rest of the body keeps what it does")
        self.amount, _ = self._slider(pg, "Amount", "How far they go into it", 0, 1)
        self.amount.setValue(TICKS)
        box.body_layout.addLayout(pg)
        self.pose_btn = self._button("Apply Pose", "personPose", "They go over into the pose and hold it", self.strike)
        box.body_layout.addWidget(self.pose_btn)
        v.addWidget(box)
        v.addStretch(1)
        return w

    def _face(self) -> QWidget:
        w, v = self._page()
        self.face_note = _faint()
        v.addWidget(self.face_note)
        self.head_btn = self._button("Open Face Editor…", "personHead", "Dots and sliders on their own face, ready expressions, talking, blinks and where they look",
                                     lambda: self.win.show_head(self.name))
        v.addWidget(self.head_btn)
        v.addStretch(1)
        return w

    # -- what there is to choose from ---------------------------------------------------------------------------------
    def _fill(self) -> None:
        """The shelves, read once when the page is first seen."""
        if self._filled:
            return
        self._filled = True
        e = self.win.engine
        for n, a in e.list_ages()["ages"].items():
            self.age_name.addItem(words(n), a["years"])
        self.age_name.insertItem(0, "Other", None)
        self.age_name.setCurrentIndex(0)
        got = e.list_outfits()
        self._colours, self._fabrics = got["colours"], got["fabrics"]
        for n, o in ({"none": {"about": "only the shirt and shorts they come with"}} | got["outfits"]).items():
            it = QListWidgetItem("No outfit" if n == "none" else words(n))
            it.setData(Qt.ItemDataRole.UserRole, n)
            it.setToolTip(o["about"].capitalize())
            self.outfits.addItem(it)
        self._armors = e.list_armors()
        for n, o in ({"none": {"about": "no armor"}} | self._armors["armors"]).items():
            it = QListWidgetItem("No armor" if n == "none" else words(n))
            it.setData(Qt.ItemDataRole.UserRole, n)
            it.setToolTip(o["about"].capitalize())
            self.armors.addItem(it)
        for n in ("all", *self._armors["pieces"], *(x for x in self._armors["names"] if x not in self._armors["pieces"])):
            self.armor_part.addItem("All Pieces" if n == "all" else words(n), n)
        for k, shelf in (("metal", self._armors["metals"]), ("trim", self._armors["metals"]), ("leather", self._armors["leathers"])):
            if k == "trim":
                self.armor_pick[k].addItem("None", "none")
            for n, rgb in shelf.items():
                self.armor_pick[k].addItem(chip(rgb), words(n), n)
            if k != "leather":
                self.armor_pick[k].addItem(chip(self._armors["leathers"]["brown"]), "Leather", "leather")
        for k, shelf in (("finish", "finishes"), ("edge", "edges"), ("style", "helms"), ("emblem", "emblems")):
            for n in self._armors[shelf]:
                self.armor_pick[k].addItem(words(n), n)
        got = e.list_hairstyles()
        for n in ("none", *got["styles"]):
            self.style_.addItem("No Hair" if n == "none" else words(n), n)
        from ..hair.pigment import preview_colour

        self._hair_colours = got["colours"]
        for n, c in got["colours"].items():
            self.hair_colour.addItem(chip(preview_colour(c["melanin"], c["redness"], np.array([0.5]))[0] ** (1 / 2.2)), words(n), n)
        for box, names in ((self.beard, got["beards"]), (self.brows, got["brows"])):
            for n in names:
                box.addItem(words(n), n)
        self._motions = {m["name"]: m for m in e.list_character_motions()["motions"]}
        self.kind.addItem("All", "")
        for k in dict.fromkeys(m.get("group", "") for m in self._motions.values()):
            self.kind.addItem(KINDS.get(k, words(k)), k)
        for n, m in self._motions.items():
            it = QListWidgetItem(words(n))
            it.setData(Qt.ItemDataRole.UserRole, n)
            it.setToolTip(m["about"])
            self.motions.addItem(it)
            if m.get("speed"):
                self.gait.addItem(words(n), n)
        self.gait.setCurrentIndex(max(0, self.gait.findData("walk")))
        for p in e.list_character_poses()["poses"]:
            self.pose.addItem(words(p["name"]), p["name"])
            self.pose.setItemData(self.pose.count() - 1, p["about"], Qt.ItemDataRole.ToolTipRole)
        self._filter()

    def _filter(self) -> None:
        kind, text = self.kind.currentData() or "", self.finder.text().strip().lower()
        first = None
        for i in range(self.motions.count()):
            it = self.motions.item(i)
            m = self._motions[it.data(Qt.ItemDataRole.UserRole)]
            on = (not kind or m.get("group") == kind) and (not text or text in f"{it.text()} {m['about']}".lower())
            it.setHidden(not on)
            first = it if on and first is None else first
        now = self.motions.currentItem()
        if now is None or now.isHidden():
            if first is None:
                self.motions.setCurrentRow(-1)
            else:
                self.motions.setCurrentItem(first)
        self._motion_picked()

    def _motion_picked(self) -> None:
        it = self.motions.currentItem()
        m = self._motions[it.data(Qt.ItemDataRole.UserRole)] if it is not None else None
        self.motion_note.setText("No motion by that name" if m is None else f"{m['about'].capitalize()}. {m['seconds']:.1f} s"
                                 + (", repeats" if m.get("loop") else "") + (f", {m['speed']:.1f} m/s" if m.get("speed") else ""))  # fmt: skip
        self.in_place.setEnabled(bool(m and m.get("speed")))
        self.do_btn.setEnabled(m is not None and self.name is not None and not self.busy)

    # -- state ----------------------------------------------------------------------------------------------------
    def person(self):
        return next((c for c in self.win.engine.scene.characters if c.name == self.name), None)

    def pick(self, name: str | None) -> None:
        """Work on this person (None: make a new one); someone in the scene is selected too."""
        self.cancel()
        self.name = name
        if name is not None and self.win.selected != name:
            self.win.select(name)
        if name is None:
            self.tabs.setCurrentIndex(0)
        self.reload(True)

    def selected(self) -> None:
        """Another object is selected: a person there is the one to work on."""
        names = [c.name for c in self.win.engine.scene.characters]
        if self.win.selected in names and self.win.selected != self.name:
            self.cancel()
            self.name = self.win.selected
            if self.isVisible():
                self.reload(True)

    def showEvent(self, e) -> None:
        super().showEvent(e)
        self.reload(True)

    def hideEvent(self, e) -> None:
        super().hideEvent(e)
        self.cancel()

    def reload(self, fresh: bool = False) -> None:
        """Show the scene as it is. ``fresh``: the Body form too, which otherwise keeps what is being typed."""
        self._fill()
        names = [c.name for c in self.win.engine.scene.characters]
        if self.name not in names and self.name is not None or self.name is None and names and self.who.count() == 0:
            self.cancel()  # a click it waits for was for someone else
            sel = self.win.selected
            self.name, fresh = sel if sel in names else names[0] if names else None, True
        c = self.person()
        self._loading = True
        try:
            self.who.clear()
            for n in names:
                self.who.addItem(n, n)
            self.who.addItem(NEW, None)
            self.who.setCurrentIndex(names.index(self.name) if self.name in names else len(names))
            for i in range(1, self.tabs.count()):
                self.tabs.setTabEnabled(i, c is not None)
            self._show_body(c, fresh or self._shown != (self.name, c and c.package))
            self._shown = (self.name, c and c.package)
            if c is not None:
                self._show_clothes(c)
                self._show_armor(c)
                self._show_hide(c)
                self._show_hair(c)
                self._show_targets()
                self._show_face(c)
        finally:
            self._loading = False
        self._body_changed()
        self._show_busy()

    def _show_busy(self) -> None:
        on = bool(self.busy)
        whose = f"{self.busy_who}: " if self.busy_who not in (None, self.name) else ""
        self.note.setText(f"{whose}{self.busy_word}…" if on else "" if self.name else "No one is selected. Set Name and Age, then press Add Person.")
        self.note.setVisible(bool(self.note.text()))
        self.stop_btn.setVisible(self.busy == "fit_outfit")
        for i in range(self.tabs.count()):
            scroll: Any = self.tabs.widget(i)
            scroll.widget().setEnabled(not on)
        self.who.setEnabled(not on)
        self._motion_picked()

    def _show_body(self, c, fresh: bool) -> None:
        from dataclasses import asdict

        from ..character.person import spec_of

        spec = spec_of(c.package) if c is not None else None
        mine = c is None or spec is not None
        self.form.setVisible(mine)
        self.look.setVisible(mine)
        self.make_btn.setVisible(mine)
        self.elsewhere.setVisible(not mine)
        self.create_btn.setVisible(not mine)
        self._form_row(self.new_name, c is None)
        self._was = asdict(spec) if spec is not None else {}
        if not fresh or not mine:
            return
        d = self._was or {"age": 25.0, "sex": "female", "weight": 0.5, "height_m": 0.0, "face": {}, "tone": 0.3, "eyes": "brown"}
        self.age.setValue(d["age"])
        self.sex.setCurrentIndex(self.sex.findData(d["sex"]))
        self._put(self.weight, d["weight"])
        self.height_cm.setValue(100 * d["height_m"])
        for k, s in self.faces.items():
            self._put(s, min(1.0, float(d["face"].get(k, 0.0))))
        self._put(self.tone, d["tone"])
        self.eyes.setCurrentIndex(self.eyes.findData(d["eyes"]))
        self.ears.setChecked(d.get("ears", True))
        if c is None:
            taken, n = set(self.win.engine.scene.object_names()), 1
            while f"Person {n}" in taken:
                n += 1
            self.new_name.setText(f"Person {n}")
        self._asked_body = self._body_values()  # the form as it opened: only what is moved from here is sent

    def _form_row(self, w: QWidget, on: bool) -> None:
        g: Any = self.form_grid
        r = g.getItemPosition(g.indexOf(w))[0]
        for col in range(3):
            it = g.itemAtPosition(r, col)
            if it is not None and it.widget() is not None:
                it.widget().setVisible(on)

    def _body_values(self) -> dict[str, Any]:
        return {"age": self.age.value(), "sex": self.sex.currentData(), "weight": self._value(self.weight),
                "height_m": round(self.height_cm.value() / 100, 3), "face": {k: self._value(s) for k, s in self.faces.items() if s.value()},
                "tone": self._value(self.tone), "eyes": self.eyes.currentData(), "ears": self.ears.isChecked()}  # fmt: skip

    def _changes(self) -> dict[str, Any]:
        was = getattr(self, "_asked_body", {})
        now = self._body_values()
        out = {k: v for k, v in now.items() if v != was.get(k)}
        if ("age" in out or "sex" in out) and now["height_m"]:
            out["height_m"] = now["height_m"]  # else a new age or sex takes its usual height, and the form shows this one
        return out

    def _body_changed(self) -> None:
        if self._loading or not hasattr(self, "make_btn"):
            return
        i = next((i for i in range(1, self.age_name.count()) if self.age_name.itemData(i) == self.age.value()), 0)
        self.age_name.setCurrentIndex(i)
        if self.name is None:
            text = self.new_name.text().strip()
            why = "Give them a name" if not text else f"There is already something called {text}" if text in self.win.engine.scene.object_names() else ""
            self.make_btn.setText("Add Person")
        else:
            why = "" if self._changes() else "Change something above first"
            self.make_btn.setText(f"Change {self.name}")
        self.make_btn.setEnabled(not why and not self.busy)
        self.make_btn.setToolTip(why or "Makes the body: about 15 seconds, and 1 to 3 minutes more with skin colors")

    def _show_clothes(self, c) -> None:
        from ..character.wardrobe import settings_of

        self._show_sewn()

        worn = settings_of(c.outfit) if c.outfit else {}
        now = worn.get("outfit", "none")
        for i in range(self.outfits.count()):
            if self.outfits.item(i).data(Qt.ItemDataRole.UserRole) == now:
                self.outfits.setCurrentRow(i)
        self.fit.setEnabled(bool(worn))
        self.fit.setCurrentIndex(max(0, self.fit.findData(worn.get("fit", "regular"))))
        while (it := self.pieces_grid.takeAt(0)) is not None:
            w = it.widget()
            if w is not None:
                w.hide()
                w.deleteLater()
        self._pieces = {}
        self.pieces_box.setVisible(bool(worn))
        left = list(c.outfit.get("without", [])) if worn else []
        for r, p in enumerate([*worn.get("pieces", {}), *left]):
            v = worn["pieces"].get(p)
            on = QCheckBox(words(p))
            on.setChecked(v is not None)
            on.setToolTip("Wears it")
            on.toggled.connect(lambda _on: self._leave_out())
            colour = QPushButton()
            colour.setAccessibleName(f"{words(p)} color")
            colour.setToolTip("Its color")
            fabric = self._combo(self._fabrics)
            fabric.setAccessibleName(f"{words(p)} fabric")
            fabric.setToolTip("Its fabric")
            if v is not None:
                colour.setIcon(chip(v["colour"]))
                fabric.setCurrentIndex(max(0, fabric.findData(v["fabric"])))
            colour.clicked.connect(lambda _=False, p=p, b=colour: self._colour_menu(p).exec(b.mapToGlobal(b.rect().bottomLeft())))
            fabric.activated.connect(lambda _i, p=p, f=fabric: self.send("character_outfit", "Changing the clothes", fabrics={p: f.currentData()}))
            colour.setEnabled(v is not None)
            fabric.setEnabled(v is not None)
            for i, w in enumerate((on, colour, fabric)):
                self.pieces_grid.addWidget(w, r, i)
            self._pieces[p] = (on, colour, fabric)

    def _show_armor(self, c) -> None:
        from ..character import armor as A

        worn = A.settings_of(c.armor) if c.armor else {}
        for i in range(self.armors.count()):
            if self.armors.item(i).data(Qt.ItemDataRole.UserRole) == worn.get("armor", "none"):
                self.armors.setCurrentRow(i)
        for w in (self.armor_box, self.arms_out, self.armor_copy):
            w.setVisible(bool(worn))
        if not worn:
            return
        self.arms_out.setChecked(c.armor.get("arms_out", True))
        part = self.armor_part.currentData()
        mine = list(worn["pieces"]) if part == "all" else [n for n in A._spread(part) if n in worn["pieces"]]
        self.armor_on.setVisible(part != "all")
        self.armor_on.setChecked(bool(mine))
        kind = None if part == "all" else A.KIND[A._spread(part)[0]]
        has = set(A.ALL) | (set() if kind is None else set(A.PIECES[kind]))
        full = worn["pieces"][mine[0]] if mine else {}
        self._armor_worn = [worn["pieces"][n] for n in mine]
        for k, row in self.armor_rows.items():
            for x in row:
                x.setVisible(k in has)
                x.setEnabled(bool(mine))
            if k not in has or not mine:
                continue
            if k in self.armor_pick:
                now = full[k]
                self.armor_pick[k].setCurrentIndex(self.armor_pick[k].findData(now) if isinstance(now, str) else -1)
                continue
            s = self.armor_num[k]
            lo, hi = A.LAMES[str(kind)] if k == "lames" else A.LIMITS[k]
            s.setProperty("lo", lo)
            s.setProperty("hi", hi)
            if k in A.WHOLE:  # an arrow key goes to the next number
                s.setSingleStep(round(TICKS / (hi - lo)))
                s.setPageStep(s.singleStep())
            self._put(s, full[k])
            self.armor_val[k].setText(self._words(s))  # (the same place on another scale)

    def _arm(self, armor: str) -> None:
        c = self.person()
        if c is not None and armor != (c.armor.get("armor", "none") if c.armor else "none"):
            self.send("character_armor", "Fitting the armor", armor=armor)

    # stones and marble
    def _show_hide(self, c) -> None:
        from ..character import hide as H
        from ..character import pattern as P

        try:
            full = H.settings_of(c.hide)
        except ValueError:
            full = {}
        worn = c.hide.get("pattern", "")
        self.hide_pattern.clear()
        self.hide_pattern.addItem("None", "none")
        for n, about in P.names().items():
            self.hide_pattern.addItem(words(n), n)
            self.hide_pattern.setItemData(self.hide_pattern.count() - 1, about, Qt.ItemDataRole.ToolTipRole)
        self.hide_pattern.setCurrentIndex(next((i for i in range(1, self.hide_pattern.count()) if P.same(self.hide_pattern.itemData(i), worn)), 0 if not worn else -1))
        for w in (self.hide_box, self.hide_stone_box):
            w.setVisible(bool(worn))
        area = self.hide_area.currentData()
        areas = full.get("areas", {})
        on = bool(areas) if area == "all" else area in areas
        self.hide_on.setVisible(area not in ("all", "painted"))
        self.hide_on.setChecked(on)
        table = H.ALL if area == "all" else H.area_table(area)
        own = {**{k: v[0] for k, v in H.ALL.items()}, **c.hide.get("all", {})} if area == "all" else areas.get(area, {})
        for k, row in self.hide_rows.items():
            has = area in H.PAIRS if k == "side" else k in table
            for x in row:
                x.setVisible(has)
                x.setEnabled(on)
            if not has:
                continue
            if k == "side":
                self.hide_side.setCurrentIndex(self.hide_side.findData(own.get("side", "both")))
                continue
            usual, lo, hi, _tip = table[k]
            s = self.hide_num[k]
            s.setProperty("lo", lo)
            s.setProperty("hi", hi)
            self._put(s, own.get(k, usual))
            s.valueChanged.emit(s.value())  # (the same place on another scale)
        for sliders, has_, usual_ in ((self.hide_whole, full, H.WHOLE), (self.hide_marble, full.get("marble", {}), H.MARBLE)):
            for k, s in sliders.items():
                self._put(s, has_.get(k, usual_[k][0]))

    def _hide_send(self, word: str, **what) -> None:
        self.send("character_hide", word, **what)

    def _hide_wear(self) -> None:
        from ..character import hide as H

        c, pattern = self.person(), self.hide_pattern.currentData()
        if c is None:
            return
        first = pattern != "none" and not c.hide.get("areas") and not c.hide.get("copies")
        self._hide_send("Growing the stones" if pattern != "none" else "Taking the stones off", pattern=pattern, **({"areas": {a: {} for a in H.FIRST_AREAS}} if first else {}))

    def _hide_area_on(self, on: bool) -> None:
        self._hide_send("Growing the stones", areas={self.hide_area.currentData(): {} if on else None})

    def _hide_set(self, k: str, value) -> None:
        area = self.hide_area.currentData()
        what: dict[str, Any] = {"settings": {k: value}} if area == "all" else {"areas": {area: {k: value}}}
        self._hide_send("Changing the stones", **what)

    def _armor_set(self, k: str, value) -> None:
        part = self.armor_part.currentData()
        what: dict[str, Any] = {"settings": {k: value}} if part == "all" else {"pieces": {part: {k: value}}}
        self.send("character_armor", "Changing the armor", **what)

    def _armor_number(self, k: str) -> None:
        from ..character.armor import WHOLE

        s = self.armor_num[k]
        v = self._value(s)
        if k in WHOLE:
            v = round(v)
            if all(p.get(k) == v for p in self._armor_worn):  # let go before the next number: back to where it was
                self._loading = True
                self._put(s, v)
                self._loading = False
                return
        self._armor_set(k, v)

    def _armor_off(self, on: bool) -> None:
        from ..character import armor as A

        c = self.person()
        if self._loading or c is None or not c.armor:
            return
        mine = set(A._spread(self.armor_part.currentData()))
        left = {n for p in A.without_of(c.armor) for n in A._spread(p)}
        self.send("character_armor", "Changing the armor", without=[n for n in A.names() if n in (left - mine if on else left | mine)])

    def _armor_copy(self) -> None:
        part = self.armor_part.currentData()
        self.send("armor_to_objects", "Copying the plates", pieces=None if part == "all" else [part])

    def _colour_menu(self, piece: str) -> QMenu:
        menu = QMenu(self)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        for n, rgb in self._colours.items():
            menu.addAction(chip(rgb), words(n), lambda n=n: self._colour_piece(piece, n))
        menu.addSeparator()
        menu.addAction("Custom Color…", lambda: self._own_colour(piece))
        return menu

    def _colour_piece(self, piece: str, colour) -> None:
        self.send("character_outfit", "Changing the clothes", colours={piece: colour})

    def _own_colour(self, piece: str) -> None:
        d = colour_dialog(None, self, f"{words(piece)} color")
        d.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        d.colorSelected.connect(lambda q: self._colour_piece(piece, [round(x, 4) for x in (q.redF(), q.greenF(), q.blueF())]))
        d.open()

    def _show_hair(self, c) -> None:
        from ..character.hairdo import BEARD_AGE, CUT, LENGTHS, settings_of

        age = float(self._was.get("age", 0.0))
        now = settings_of(c.hairstyle, age) if c.hairstyle else {}
        style = now.get("style", "none")
        self.style_.setCurrentIndex(max(0, self.style_.findData(style)))
        lo, hi = LENGTHS.get(style, (0.2, 1.3) if style in CUT else (0.4, 4.0))
        self.hair["length"].setProperty("lo", lo)
        self.hair["length"].setProperty("hi", hi)
        for k, s in self.hair.items():
            s.setEnabled(style != "none" and bool(self._was))
            self._put(s, now.get(k, 0.0 if k not in ("length", "volume") else 1.0))
        pigment = (now.get("melanin"), now.get("redness"))
        i = next((self.hair_colour.findData(n) for n, h in self._hair_colours.items() if (h["melanin"], h["redness"]) == pigment), -1)
        self.hair_colour.setCurrentIndex(i)  # (-1: a colour of its own, or none picked)
        self.hair_colour.setEnabled(bool(self._was))
        self.style_.setEnabled(bool(self._was))
        self.beard.setCurrentIndex(max(0, self.beard.findData(now.get("beard", "none"))))
        self._put(self.beard_length, now.get("beard_length", 1.0))
        self.brows.setCurrentIndex(max(0, self.brows.findData(now.get("brows", "natural"))))
        old_enough = bool(self._was) and age >= BEARD_AGE
        self.beard.setEnabled(old_enough)
        self.beard_length.setEnabled(old_enough and "beard" in now)
        self.brows.setEnabled(bool(self._was))
        self.beard_note.setText("" if old_enough else f"Beards are for people of {BEARD_AGE} and older." if self._was else
                                "Hair and beards are for people made on this page.")  # fmt: skip
        self.beard_note.setVisible(not old_enough)

    def _show_targets(self) -> None:
        kept = self.target.currentData()
        self.target.clear()
        self.target.addItem("Click in the view", None)
        for o in self.win.engine.list_objects()["objects"]:
            if o["id"] != self.name:
                self.target.addItem(o["name"], o["id"])
        self.target.setCurrentIndex(max(0, self.target.findData(kept)) if kept else 0)

    def _show_face(self, c) -> None:
        from ..character import face as F

        try:
            can = F.find(c.package) is not None
        except (OSError, ValueError, KeyError):
            can = False
        self.head_btn.setVisible(can)
        self.face_note.setText("" if can else f"{c.name}'s face can't move. People made on this page have one that can.")
        self.face_note.setVisible(not can)

    # -- what the window tells the page ----------------------------------------------------------------------------------
    def on_done(self, name: str, result) -> None:
        """A command that changes the scene finished."""
        if name in ("step", "build", "reset"):  # frames, not edits: nothing here changed
            return
        mine = name == self.busy
        if mine:
            self.busy = ""
            if name == "fit_outfit":
                self.win.engine.cancel_fit(False)  # a stop pressed as it ended is not meant for the next one
            if name == "new_person" and self.name is None:
                self.name = result["name"]
            if name in ACT_EDITS and result.get("in_the_way"):
                self.win.notice(f"{self.busy_who} walks through {', '.join(result['in_the_way'])}: go round it with two walks", 8000)
        if self.isVisible():
            self.reload(mine and name in ("new_person", "change_person") and self.busy_who in (None, self.name))
        if mine and name in ("dress", "load_outfit"):  # cut: now sew it on, for who it was cut for (another page may be open by now)
            if result.get("ignored"):
                self.win.notice(f"Left out, not something we can sew yet: {', '.join(map(str, result['ignored']))}", 8000)
            elif name == "load_outfit" and result.get("notes"):
                self.win.notice("; ".join(map(str, result["notes"])), 8000)
            self.busy, self.busy_word = "fit_outfit", "Fitting the outfit"
            self.win.send("fit_outfit", name=self.busy_who)
            if self.isVisible():
                self._show_busy()

    def on_failed(self, message: str) -> None:
        name, _, why = message.partition(":")
        if name == self.busy:
            self.busy = ""
            if self.isVisible():
                self.reload()
            if self.busy_who != self.name:  # someone else's page is open
                self.win.notice(f"{self.busy_who or 'New person'}: {why.strip()}", 8000)
                return
            self.note.setText(why.strip())
            self.note.show()

    # -- actions --------------------------------------------------------------------------------------------------
    def send(self, command: str, word: str, **args) -> None:
        if self.name is None or self.busy or self._loading:
            return
        self.cancel()
        self.busy, self.busy_word, self.busy_who = command, word, self.name
        self.win.send(command, name=self.name, **args)
        self._show_busy()

    def make(self) -> None:
        if not self.make_btn.isEnabled() or self.busy:
            return
        slow = " (a minute or more)" if self.look.isChecked() else ""
        if self.name is not None:
            self.send("change_person", f"Changing {self.name}{slow}", look=self.look.isChecked(), **self._changes())
            return
        d = self._body_values()
        self.busy, self.busy_word, self.busy_who = "new_person", f"Making {self.new_name.text().strip()}{slow}", None
        at = [round(x, 3) for x in self.win.viewport.middle_point()] if self.win.engine.scene.characters else [0.0, 0.0, 0.0]
        self.win.send("new_person", name=self.new_name.text().strip(), look=self.look.isChecked(), position=at, **d)
        self._show_busy()

    def open_create(self) -> None:
        self.win.create_dock.show()
        self.win.create_dock.raise_()

    def _wear(self, outfit: str) -> None:
        c = self.person()
        if c is not None and outfit != (c.outfit.get("outfit", "none") if c.outfit else "none"):
            self.send("character_outfit", "Cutting the clothes", outfit=outfit)

    def _leave_out(self) -> None:
        if not self._loading:
            self.send("character_outfit", "Changing the clothes", without=[p for p, (on, *_r) in self._pieces.items() if not on.isChecked()])

    def _colour_hair(self) -> None:
        self.send("character_facial_hair", "Coloring the hair", colour=self.hair_colour.currentData())  # of the head, brows and beard

    def _hair_set(self, k: str) -> None:
        self.send("character_hair", "Growing the hair", style=self.style_.currentData(), settings={k: self._value(self.hair[k])})

    def _beard_set(self) -> None:
        self.send("character_facial_hair", "Growing the beard", length=self._value(self.beard_length))

    def _begin(self) -> int | None:
        return self.win.slider.value() if self.start.currentData() == "playhead" else None

    def act(self, command: str, word: str, **args) -> None:
        self.send(command, word, frame=self._begin(), **args)

    def play(self) -> None:
        it = self.motions.currentItem()
        if it is not None:
            self.act("character_motion", it.text(), motion=it.data(Qt.ItemDataRole.UserRole), seconds=self.seconds.value(), speed=self.speed.value(),
                     mirror=self.mirror.isChecked(), in_place=self.in_place.isEnabled() and self.in_place.isChecked())  # fmt: skip

    def strike(self) -> None:
        self.act("character_pose", self.pose.currentText(), pose=self.pose.currentData(), part=self.part.currentData(), amount=self._value(self.amount))

    # a direction goes to the thing named in the list, or waits for one click in the view
    def direct(self, command: str) -> None:
        if self.busy or self.name is None:
            self._mark(None)
            return
        if self.asked == command:
            self.cancel()
            return
        if self.target.currentData() is not None:
            self.cancel()  # another direction may be waiting for its click
            self._mark(None)
            self._go(command, self.target.currentData())
            return
        self.wait_for(command)

    def wait_for(self, command: str) -> None:
        """The next click in the view is the place."""
        self._mark(command)
        self.win.viewport.on_spot = self.clicked
        self.win.viewport.setCursor(Qt.CursorShape.CrossCursor)
        self.note.setText(f"Click the place {PLACES[command]} in the view. Esc leaves it.")
        self.note.show()

    def _mark(self, command: str | None) -> None:
        self.asked = command
        for k, b in self.go.items():
            b.setChecked(k == command)

    def cancel(self) -> bool:
        """Stop waiting for a click; True when it was."""
        if self.asked is None:
            return False
        self._mark(None)
        self.win.viewport.on_spot = None
        self.win.viewport.unsetCursor()
        self._show_busy()
        return True

    def clicked(self, point, thing: str | None) -> None:
        """The place clicked in the view, and the object there."""
        command = self.asked
        if command is None:
            return
        if point is None:
            self.note.setText("There is nothing there: click the ground or a thing.")
            return
        self.cancel()
        p = [round(float(x), 3) for x in point]
        named = thing is not None and thing != self.name
        if command == "character_look_at":
            people = {c.name for c in self.win.engine.scene.characters}
            self._go(command, thing if named and thing in people else p)
        elif command == "character_sit_on":
            self._go(command, thing if named else p)
        else:
            c = self.person()
            floor = float(c.position[2]) if c is not None else 0.0
            self._go(command, thing if named and p[2] > floor + GROUND else p[:2])

    def _go(self, command: str, target) -> None:
        if command == "character_look_at":
            self.send(command, "Looking there", target=target, frame=self.win.slider.value())
        elif command == "character_walk_to":
            self.act(command, "Walking there", target=target, gait=self.gait.currentData())
        elif command == "character_sit_on":
            self.act(command, "Sitting down", seat=target, gait=self.gait.currentData(), seconds=self.sit_for.value())
        else:
            self.act(command, "Turning there", target=target)


__all__ = ["PERSON_EDITS", "PersonPanel"]
