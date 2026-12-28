# SPDX-License-Identifier: GPL-3.0-or-later
"""The menus and questions of placing things (core/placing_commands.py): Add > Image and Add > Cable, and in the Object menu Drop and
Settle, Drop Copies and Hang on Cable. Guide: docs/PLACING.md."""

from __future__ import annotations

import os
import re
from functools import partial
from typing import Any

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QMenu, QPushButton, QVBoxLayout, QWidget

from ..camera.optics import n, pick, yes
from ..core import attach as AT
from ..core import placing_nodes as PN
from ..core.placing_commands import HOW, MOST, SHAPES, VIEWS
from ..core.render_options import Option, whole
from .icons import icon
from .option_form import OptionForm
from .stage import dialogs as DLG

FILES = "Pictures and videos (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff *.mp4 *.mov *.mkv *.webm);;All files (*)"
SIDES = {"front": "Front", "right": "Side (Right)", "left": "Left", "back": "Back", "top": "Top"}
WORDS = (("left", "left"), ("right", "right"), ("back", "back|rear"), ("top", "top"), ("front", "front"), ("right", "side|profile"), ("front", "face"), ("top", "plan"))
BODY = {  # Blender's Rigid Body words
    "shape": Option("Physics", pick("Shape", SHAPES, "compound: their own shape, hollows too. convex hull: as if wrapped tight, which is faster"), SHAPES[0], "Collisions: Shape"),
    "friction": Option("Physics", n("Friction", "", *HOW["friction"][1:], (0.0, 1.0), 0.01, 2, "Higher piles steeper"), 0.5, "Friction"),
    "bounciness": Option("Physics", n("Bounciness", "", 0.0, 1.0, (0.0, 1.0), 0.01, 2, "How much of its speed a thing keeps when it hits something"), 0.0, "Bounciness"),
    "density": Option("Physics", n("Density", "kg/m3", *HOW["density"][1:], (100.0, 8000.0), 10.0, 0, "Water is 1000, wood about 600, steel 7850"), 1000.0, "Calculate Mass: Density"),
    "damping_translation": Option("Physics", n("Damping Translation", "", 0.0, 1.0, (0.0, 1.0), 0.01, 2, "Speed lost over time"), 0.04, "Damping Translation"),
    "damping_rotation": Option("Physics", n("Damping Rotation", "", 0.0, 1.0, (0.0, 1.0), 0.01, 2, "Spin lost over time"), 0.1, "Rotation"),
    "substeps": Option("Physics", whole("Substeps per Frame", 1, 100, (4, 20), "More for small, fast or stacked things"), 8, "Substeps per Frame"),
    "iterations": Option("Physics", whole("Solver Iterations", 1, 200, (4, 40), "More keeps tall stacks stiffer"), 8, "Solver Iterations"),
    "seconds": Option("Physics", n("At Most", "s", 0.1, 120.0, (1.0, 20.0), 0.5, 1, "The fall ends when all lie still, or after this long"), 10.0),
}
SETTLE = {"bake_to_keyframes": Option("Drop", yes("Bake to Keyframes", "Keeps the fall itself as keys from this frame on, not only where things end"), False, "Bake to Keyframes"), **BODY}
DROP = {
    "count": Option("Drop", whole("Count", 1, MOST, (1, 60), "How many copies fall, taking what is picked in turn"), 12),
    "spread": Option("Drop", n("Spread", "m", 0.0, 1000.0, (0.0, 2.0), 0.01, 2, "The radius they are dropped within. 0: what fits"), 0.0),
    "random_size": Option("Drop", n("Random Size", "", 0.0, 0.9, (0.0, 0.5), 0.01, 2, "0.2: up to a fifth smaller or larger"), 0.1),
    "seed": Option("Drop", whole("Seed", 0, 1_000_000, (0, 100), "Another number, another pile"), 0),
    **BODY,
}
HANG = {
    "count": Option("Hang", whole("Count", 1, 100_000, (1, 40)), 8),
    "drop": Option("Hang", n("Drop", "m", 0.0, 10_000.0, (0.0, 1.0), 0.01, 3, "How far below the cable"), 0.0),
    "size": Option("Hang", n("Size", "", 0.0001, 10_000.0, (0.1, 4.0), 0.01, 3), 1.0),
    "random_turn": Option("Hang", n("Random Rotation", "deg", 0.0, 360.0, (0.0, 360.0), 1.0, 0), 0.0),
    "uneven": Option("Hang", n("Randomness", "", 0.0, 1.0, (0.0, 1.0), 0.01, 2, "0: all the same way apart"), 0.0),
    "seed": Option("Hang", whole("Seed", 0, 1_000_000, (0, 100)), 0),
}
READY = {"hang": Option("Hang", pick("What", PN.HANG[1:], "Pick objects together with the cable to hang those instead"), PN.HANG[1])}


class Ask(DLG.GlassDialog):
    """A few words, the settings, and a button that says what happens."""

    def __init__(self, parent, title: str, words: str, options: dict, go: str, now: dict | None = None):
        super().__init__(parent)
        self.set_art("physics")
        self.setObjectName("placingAsk")
        self.setWindowTitle(title)
        lay = QVBoxLayout(self)
        says = QLabel(words)
        says.setWordWrap(True)
        lay.addWidget(says)
        self.form = OptionForm(options, now or {}, name="placingOptions")
        self.form.filter.setVisible(len(options) > 8)
        lay.addWidget(self.form, 1)
        self.buttons = _buttons(self, go)
        lay.addWidget(self.buttons)
        self.resize(420, 210 + 26 * min(len(options), 10))

    def values(self) -> dict:
        return self.form.values()


class AskPictures(DLG.GlassDialog):
    """Which picture stands on which side, and how tall what they show is."""

    def __init__(self, parent, files: dict[str, str], start: str = ""):
        super().__init__(parent)
        self.set_art("shading_texture")
        self.setObjectName("placingPictures")
        self.setWindowTitle("Front and Side Images")
        self._start = start
        lay = QVBoxLayout(self)
        says = QLabel("Every picture comes out the same height and stands behind the middle, turned to its view. Crop them alike: feet on the lower edge, top of the head on the upper one.")
        says.setWordWrap(True)
        lay.addWidget(says)
        self.fields: dict[str, QLineEdit] = {}
        for k, word in SIDES.items():
            row = QWidget()
            h = QHBoxLayout(row)
            h.setContentsMargins(0, 0, 0, 0)
            label = QLabel(word)
            label.setMinimumWidth(90)
            field = self.fields[k] = QLineEdit(files.get(k, ""))
            field.setObjectName(f"placingPicture_{k}")
            field.setAccessibleName(f"{word} picture")
            field.setPlaceholderText("None")
            find = QPushButton("Browse")
            find.setObjectName(f"placingBrowse_{k}")
            find.setAccessibleName(f"Browse for the {word.lower()} picture")
            find.setAutoDefault(False)
            find.clicked.connect(lambda _=False, k=k: self._browse(k))
            for w in (label, field, find):
                h.addWidget(w)
            field.textChanged.connect(self._ready)
            lay.addWidget(row)
        self.form = OptionForm({
            "height": Option("Pictures", n("Height", "m", 0.001, 10_000.0, (0.1, 3.0), 0.01, 3, "How tall what they show really is"), 1.8),
            "opacity": Option("Pictures", n("Opacity", "", 0.0, 1.0, (0.0, 1.0), 0.05, 2), 1.0, "Opacity"),
        }, {}, name="placingPictureOptions")  # fmt: skip
        self.form.filter.hide()
        lay.addWidget(self.form, 1)
        self.buttons = _buttons(self, "Add")
        lay.addWidget(self.buttons)
        self.resize(520, 420)
        self._ready()

    def _browse(self, side: str) -> None:
        path, _ = QFileDialog.getOpenFileName(self, f"{SIDES[side]} Picture", self._start, FILES)
        if path:
            self._start = os.path.dirname(path)
            self.fields[side].setText(path)

    def _ready(self, *_a) -> None:
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(bool(self.pictures()))

    def pictures(self) -> dict[str, str]:
        return {k: f.text().strip() for k, f in self.fields.items() if f.text().strip()}


def _buttons(dialog: QDialog, go: str) -> QDialogButtonBox:
    b = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    b.button(QDialogButtonBox.StandardButton.Ok).setText(go)
    b.accepted.connect(dialog.accept)
    b.rejected.connect(dialog.reject)
    return b


def sides_of(paths: list[str]) -> dict[str, str]:
    """Which side each picture shows, from its name; those that don't say fill front, then side."""
    out: dict[str, str] = {}
    rest = []
    for p in paths:
        name = os.path.splitext(os.path.basename(p))[0].lower()
        k = next((k for k, w in WORDS if k not in out and re.search(rf"(?<![a-z])(?:{w})(?![a-z])", name)), None)
        if k is None:
            rest.append(p)
        else:
            out[k] = p
    for k, p in zip([k for k in SIDES if k not in out], rest, strict=False):
        out[k] = p
    return out


class PlacingUI:
    """The window's part: menus, questions, and what is said when a fall is over."""

    def __init__(self, win: Any):
        self.win = win
        self._last: dict[str, dict] = {}  # what each question was answered with
        self.dialog: QDialog | None = None  # the one that is open

    # -- menus ------------------------------------------------------------------------------------------
    def add_menus(self, action) -> tuple[QMenu, QMenu]:
        """Add > Image and Add > Cable. ``action`` makes the window's actions."""
        w = self.win
        w.act_add_reference = action("Reference…", lambda: self.add_picture(), None, "shading_texture", tip="A picture, sequence or video in the scene to model against. No render shows it")
        w.act_add_background = action("Background Image…", lambda: self.add_picture(background=True), None, "shading_texture", tip="The same, kept behind everything and seen from its front only")
        w.act_add_sides = action("Front and Side…", lambda: self.add_sides(), None, "shading_texture", tip="Pictures of the same thing from several sides, all the same height, each turned to its view")
        w.act_add_rope, w.act_add_cable, w.act_add_chain = (
            action(k.capitalize(), partial(self._add_cable, k), None, "outliner_data_curve",
                   tip=f"A {k} that hangs by its own weight between the two picked objects, or in front of the view") for k in PN.KINDS)
        return (_menu("Image", "shading_texture", [w.act_add_reference, w.act_add_background, w.act_add_sides]),
                _menu("Cable", "outliner_data_curve", [w.act_add_rope, w.act_add_cable, w.act_add_chain]))

    def object_actions(self, action) -> tuple:
        """Drop and Settle, Drop Copies and Hang on Cable, for the Object menu."""
        return (action("Drop and Settle…", lambda: self.settle(), None, "rigid_body", tip="The picked objects fall, knock into each other and come to rest where they land"),
                action("Drop Copies…", lambda: self.drop_copies(), None, "rigid_body", tip="Makes a pile: copies of the picked objects fall onto the one picked last"),
                action("Attach Cable…", lambda: self.hang(), None, "outliner_data_curve", tip="Hangs the picked objects, or bulbs, flags or washing, along a picked cable"))

    def _ask(self, key: str, dialog: Ask) -> dict | None:
        self.dialog = dialog
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return None
        finally:
            self.dialog = None
        got = self._last[key] = dialog.values()
        return got

    # -- pictures ---------------------------------------------------------------------------------------
    def side_seen(self) -> str:
        """The side the view looks at most squarely."""
        f = self.win.viewport.camera.basis()[0]
        from ..core.placing_commands import _turn

        return min((k for k in VIEWS if k != "bottom"), key=lambda k: float(f @ _turn(VIEWS[k])[:, 2]))

    def add_picture(self, path: str | None = None, background: bool = False, at=None) -> None:
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self.win, "Add Background Image" if background else "Add Reference Image", self._folder(), FILES)
            if not path:
                return
        self._last["folder"] = {"path": os.path.dirname(path)}
        place = [float(x) for x in at] if at is not None else self.win.viewport.middle_point()
        self.win._graph_edit("add_reference_pictures", pictures={self.side_seen(): path}, at=place, distance=0.0, background=background)

    def add_sides(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self.win, "Front and Side Pictures: Pick Them Together", self._folder(), FILES)
        if not paths:
            return
        self._last["folder"] = {"path": os.path.dirname(paths[0])}
        self.dialog = d = AskPictures(self.win, sides_of(paths), self._folder())
        try:
            if d.exec() != QDialog.DialogCode.Accepted:
                return
        finally:
            self.dialog = None
        self.win._graph_edit("add_reference_pictures", pictures=d.pictures(), at=self.win.viewport.middle_point(), **d.form.values())

    def _folder(self) -> str:
        return self._last.get("folder", {}).get("path", "")

    # -- cables -----------------------------------------------------------------------------------------
    def _add_cable(self, kind: str, _checked: bool = False) -> None:
        self.add_cable(kind)

    def add_cable(self, kind: str) -> None:
        """Between the two picked objects; from the picked one; or across the view."""
        keys = [k for k in self.win.ops.several() if not self.win.ops.is_picture(k)]
        v = self.win.viewport
        right = v.camera.basis()[1]
        if len(keys) >= 2:
            ends: dict[str, Any] = {"start_on": keys[-2], "end_on": keys[-1]}
        elif keys:
            pts = v.object_corners(keys[0])
            if pts is None:
                self.win.notice("Where that object is can't be told: pick another one, or nothing", 5000)
                return
            top = np.array([*pts.mean(0)[:2], pts[:, 2].max()])
            ends = {"start_on": keys[0], "end": [float(x) for x in top + 3.0 * right]}
        else:
            c = np.array(v.middle_point()) + [0.0, 0.0, 2.5]
            ends = {"start": [float(x) for x in c - 2.0 * right], "end": [float(x) for x in c + 2.0 * right]}
        self.win._graph_edit("hang_cable", kind=kind, **ends)

    def _is_cable(self, key: str) -> bool:
        o = self.win.ops
        end = o.end(key)
        return end is not None and o.graph["nodes"][AT.base_of(o.graph, end)]["type"] == PN.CABLE

    def hang(self) -> None:
        o = self.win.ops
        keys = o.several()
        cables = [k for k in keys if self._is_cable(k)]
        if not cables:
            self.win.notice("Pick a cable (Add > Cable), and with it the objects to hang on it", 6000)
            return
        cable = cables[-1]
        things = [k for k in keys if k not in cables]
        what = ", ".join(o.label(k) for k in things[:3]) + (f" and {len(things) - 3} more" if len(things) > 3 else "")
        words = f"Hangs {what} along {o.label(cable)}, in turn. A change to one shows on all." if things else f"Hangs ready-made things along {o.label(cable)}."
        got = self._ask("hang", Ask(self.win, "Hang on Cable", words, HANG if things else {**READY, **HANG}, "Hang", self._last.get("hang")))
        if got is None:
            return
        kind = got.pop("hang", None)
        self.win._graph_edit("hang_on_cable", cable=cable, **({"objects": things} if things else {"hang": kind}), **got)

    # -- falling ----------------------------------------------------------------------------------------
    def settle(self) -> None:
        o = self.win.ops
        keys = [k for k in o.several() if not (o.is_empty(k) or o.is_picture(k))]
        if not keys:
            self.win.notice("Pick what should fall: click it, and Shift+click for more", 5000)
            return
        what = o.label(keys[0]) if len(keys) == 1 else f"{len(keys)} objects"
        got = self._ask("settle", Ask(self.win, "Drop and Settle", f"Lets {what} fall from where they are now until they lie still, against each other and everything else that shows."
                                      if len(keys) > 1 else f"Lets {what} fall from where it is now until it lies still on what is below.", SETTLE, "Drop", self._last.get("settle")))  # fmt: skip
        if got is not None:
            self.win.notice(f"{what} falling", 600_000)
            self.win._graph_edit("settle_objects", objects=keys, frame=float(self.win.slider.value()), **got)

    def drop_copies(self) -> None:
        o = self.win.ops
        keys = [k for k in o.several() if not (o.is_empty(k) or o.is_picture(k))]
        if not keys:
            self.win.notice("Pick what to copy, then Shift+click what the copies fall onto", 6000)
            return
        things, on = (keys[:-1], keys[-1]) if len(keys) > 1 else (keys, None)
        what = ", ".join(o.label(k) for k in things[:3]) + (f" and {len(things) - 3} more" if len(things) > 3 else "")
        words = f"Drops copies of {what} onto {o.label(on)}, the one picked last." if on else f"Drops copies of {what} in a heap where the view looks. To fill something, Shift+click it last."
        got = self._ask("drop", Ask(self.win, "Drop Copies", words, DROP, "Drop", self._last.get("drop")))
        if got is not None:
            self.win.notice(f"{got['count']} copies falling", 600_000)
            place = {"on": on} if on else {"at": self.win.viewport.middle_point()}
            self.win._graph_edit("drop_copies", objects=things, frame=float(self.win.slider.value()), **place, **got)

    # -- afterwards -------------------------------------------------------------------------------------
    def done(self, name: str, result) -> None:
        """A command asked for here has run."""
        if not isinstance(result, dict):
            return
        made = {"add_reference_pictures": lambda: list(result["objects"].values()), "drop_copies": lambda: list(result["objects"]),
                "settle_objects": lambda: list(result["objects"])}.get(name, lambda: [result["id"]])()
        QTimer.singleShot(0, self.win, lambda: self.win.ops.set_picked(made))
        if "still" in result:
            word = f"{len(made)} objects lie" if len(made) > 1 else "It lies"
            self.win.notice(f"{word} still after {result['seconds']:g} s of falling" if result["still"] else
                            f"Still moving after {result['seconds']:g} s: Drop and Settle again goes on from here, or raise At Most", 8000)  # fmt: skip


def _menu(word: str, art: str, actions: list) -> QMenu:
    m = QMenu(word)
    m.setIcon(icon(art))
    m.setToolTipsVisible(True)
    for a in actions:
        m.addAction(a)
    return m
