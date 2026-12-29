# SPDX-License-Identifier: GPL-3.0-or-later
"""Body guides of the user's own: a cylinder between two joints of a person that pattern pieces can be put on."""

from __future__ import annotations

from PySide6.QtWidgets import QComboBox, QDialogButtonBox, QFormLayout, QLineEdit, QMenu, QVBoxLayout

from .stage.dialogs import StageDialog, dress
from .widgets import RealSpinBox, WholeSpinBox


def joint_words(joint: str) -> str:
    """l_lowarm reads "Left lowarm"; c_neck reads "Neck"."""
    side, _, rest = joint.partition("_")
    words = {"l": "Left ", "r": "Right ", "c": ""}
    return (words[side] + rest if side in words and rest else joint).replace("_", " ").capitalize()


class GuideDialog(StageDialog):
    def __init__(self, parent, character: str, joints: list[str], taken: set[str]):
        super().__init__(parent, "add")
        self.setWindowTitle("Add Body Guide")
        self.character = character
        v = QVBoxLayout(self)
        f = QFormLayout()
        v.addLayout(f)
        self.name = QLineEdit(next(n for n in ("Guide", *(f"Guide {i}" for i in range(2, 999))) if n not in taken))
        self.start, self.end = QComboBox(), QComboBox()
        for box, first in ((self.start, "l_lowarm"), (self.end, "l_wrist")):
            for j in joints:
                box.addItem(joint_words(j), j)
            box.setCurrentIndex(max(0, box.findData(first)))
        self.radius, self.front = RealSpinBox(), RealSpinBox()
        for s, value in ((self.radius, 6.0), (self.front, 6.0)):
            s.setRange(0.5, 200.0)
            s.setSuffix(" cm")
            s.setValue(value)
        self.points = WholeSpinBox()
        self.points.setRange(2, 12)
        self.points.setValue(4)
        for text, w, tip in (("Name", self.name, "What its places are called"), ("From", self.start, "The joint the guide starts at"),
                             ("To", self.end, "The joint it ends at"), ("Radius X", self.radius, "How far it reaches to the sides"),
                             ("Radius Y", self.front, "How far it reaches to the front and back"),
                             ("Points Around", self.points, "Places for panels around it, near each end")):
            w.setToolTip(tip)
            w.setAccessibleName(text)
            f.addRow(text, w)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        dress(buttons)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        v.addWidget(buttons)

    def values(self) -> dict:
        return {"name": self.name.text().strip() or "Guide", "character": self.character, "start": self.start.currentData(),
                "end": self.end.currentData(), "radius": self.radius.value() / 100.0, "depth": self.front.value() / 100.0,
                "points": self.points.value()}


def add_guide_actions(window, menu: QMenu) -> None:
    """The Place on Body menu's entries for guides: add one to a person, take one away."""
    from ..cloth.arrange import rest_body, rest_joints

    scene = window.engine.scene
    people = [c for c in scene.characters if rest_body(c) is not None]
    if not people:
        return

    def ask(c) -> None:
        d = GuideDialog(window, c.name, sorted(rest_joints(c)), {g["name"] for g in scene.body_guides})
        if d.exec() == StageDialog.DialogCode.Accepted:
            window.send("add_body_guide", **d.values())

    for c in people:
        act = menu.addAction("Add Body Guide..." if len(people) == 1 else f"Add Body Guide to {c.name}...")
        act.setToolTip("A cylinder between two joints that panels can be put on, for a bag, a tail or a forearm guard")
        act.triggered.connect(lambda _=False, c=c: ask(c))
    if scene.body_guides:
        sub = menu.addMenu("Remove Body Guide")
        for g in scene.body_guides:
            sub.addAction(g["name"]).triggered.connect(lambda _=False, n=g["name"]: window.send("remove_body_guide", name=n))
    menu.addSeparator()
