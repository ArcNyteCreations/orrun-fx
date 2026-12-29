# SPDX-License-Identifier: GPL-3.0-or-later
"""The sidebar's Relations: what an object is attached to and by which part, what it takes from it, when that changes in the
shot, what hangs on it, and its groups (docs/ATTACH.md)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout

from ..core import groups as GR
from ..core.commands import CommandError
from .object_pick import common_joints, joint_word
from .widgets import PropPanel

TAKES = (("Location", "It goes where the other one goes"), ("Rotation", "It turns with the other one"), ("Scale", "It grows and shrinks with the other one"))
MANY = 300  # names in a list


def _label(text: str, tip: str = "") -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("fieldLabel")
    lab.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    lab.setToolTip(tip)
    return lab


def _combo() -> QComboBox:
    c = QComboBox()
    c.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)  # a long name never widens the sidebar
    c.setMinimumContentsLength(8)
    return c


def panel(win, key: str) -> PropPanel | None:
    """Relations of an object, a camera or a lamp; None for something that has none."""
    ops, frame = win.ops, float(win.slider.value())
    try:
        at = win.engine.object_attachment(key, frame)
    except CommandError:
        return None
    out = PropPanel("Relations")
    grid = QGridLayout()
    grid.setHorizontalSpacing(8)
    grid.setVerticalSpacing(4)
    grid.setColumnStretch(1, 1)
    grid.addWidget(_label("Parent", "It moves with this one and keeps its place on it (Ctrl+P)"), 0, 0)
    to = _combo()
    to.setAccessibleName("Parent")
    to.setToolTip("It moves with this one and keeps its place on it")
    to.addItem("None", "")
    for k in dict.fromkeys([*([at["to"]] if at["to"] else []), *ops.targets([key])[:MANY]]):
        to.addItem(ops._word(k), k)
    to.setCurrentIndex(max(0, to.findData(at["to"] or "")))
    to.activated.connect(lambda _i: _attach(win, key, to.currentData()))
    grid.addWidget(to, 0, 1)
    row = 1
    if at["to"]:
        joints = ops.joints(at["to"])
        if joints:
            grid.addWidget(_label("Part"), row, 0)
            combo = part = _combo()
            part.setAccessibleName("Part")
            part.addItem("Whole Character", "")
            near = common_joints(joints)
            for j in [*near, *(j for j in joints if j not in near)]:
                part.addItem(joint_word(j), j)
            part.setCurrentIndex(max(0, part.findData(at["part"])))
            part.activated.connect(lambda _i: _attach(win, key, at["to"], combo.currentData()))
        else:
            grid.addWidget(_label("Points", "On 1 or 3 points of its mesh, by number, so that it follows a bend. Empty: on all of it"), row, 0)
            part = QLineEdit(at["part"])
            part.setPlaceholderText("Leave blank for all, or numbers: 12, 40, 77")
            part.setAccessibleName("Points")
            leave = QShortcut(QKeySequence(Qt.Key.Key_Escape), part, context=Qt.ShortcutContext.WidgetShortcut)
            leave.activated.connect(lambda: (part.setText(at["part"]), win.viewport.setFocus()))  # Esc: as it was, back to the view
            part.editingFinished.connect(lambda: _attach(win, key, at["to"], part.text().strip()) if part.text().strip() != at["part"] else None)
        grid.addWidget(part, row, 1)
        row += 1
        grid.addWidget(_label("Takes"), row, 0)
        line = QVBoxLayout()
        ticks = []
        for i, (word, tip) in enumerate(TAKES):
            t = QCheckBox(word)
            t.setToolTip(tip)
            t.setChecked(bool(at["takes"][i]))
            line.addWidget(t)
            ticks.append(t)
        for t in ticks:
            t.clicked.connect(lambda _on=False: _attach(win, key, at["to"], at["part"], takes=[x.isChecked() for x in ticks]))
        grid.addLayout(line, row, 1)
        row += 1
    out.body_layout.addLayout(grid)
    if len(at["changes"]) > 1:
        words = []
        for c in at["changes"]:
            what = f"on {ops._word(c['to'])}" + (f", {joint_word(c['part'])}" if c["part"] and ops.joints(c["to"]) else "") if c["to"] else "on its own"
            words.append(("From the start" if c["frame"] is None else f"From frame {c['frame']:g}") + f": {what}")
        lab = QLabel("\n".join(words))
        lab.setObjectName("faint")
        lab.setWordWrap(True)
        out.body_layout.addWidget(lab)
    if at["changes"]:
        line = QVBoxLayout()
        for word, how, tip in (("Clear Parent", {}, "Let it go for the whole shot; it stays where it is now"),
                               (f"Put Down at {frame:g}", {"from_here": True}, "Let it go from this frame on")):
            b = QPushButton(word)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, how=how: ops.detach(kids=[key], **how))
            line.addWidget(b)
        out.body_layout.addLayout(line)
    if at["children"]:
        b = QPushButton(f"Select Children ({len(at['children'])})")
        b.clicked.connect(lambda: ops.set_picked(at["children"]))
        out.body_layout.addWidget(b)
    _groups(win, key, out)
    return out


def _attach(win, key: str, to: str, part: str = "", takes: list | None = None) -> None:
    if not to:
        win.ops.detach(kids=[key], from_here=bool(((win.engine.scene.graph.get("props") or {}).get(key) or {}).get("parent_later")))
        return
    win._graph_edit("attach_object", objects=[key], to=to, part=part, frame=float(win.slider.value()), stretch=True, **({} if takes is None else {"takes": takes}))


def _groups(win, key: str, out: PropPanel) -> None:
    g = win.engine.scene.graph
    mine, names = GR.of(g, key), GR.names(g)
    line = QVBoxLayout()
    for n in mine:
        b = QPushButton(f"{n}  ×")
        b.setToolTip(f"Take it out of {n}")
        b.clicked.connect(lambda _=False, n=n: win.send("ungroup_objects", objects=[key], name=n))
        line.addWidget(b)
    add = _combo()
    add.setAccessibleName("Add to a Collection")
    add.addItem("Add To…", None)
    for n in names:
        if n not in mine:
            add.addItem(n, n)
    add.addItem("New Collection", "")
    add.activated.connect(lambda i: win.send("group_objects", objects=[key], name=add.currentData() or win.ops.free_group()) if i else None)
    line.addWidget(add)
    row = QHBoxLayout()
    row.setSpacing(8)
    row.addWidget(_label("Collections", "Objects shown, hidden and picked together (Ctrl+G)"), 0, Qt.AlignmentFlag.AlignTop)
    row.addLayout(line, 1)
    out.body_layout.addLayout(row)


__all__ = ["panel"]
