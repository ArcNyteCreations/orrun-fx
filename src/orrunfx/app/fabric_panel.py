# SPDX-License-Identifier: GPL-3.0-or-later
"""The sidebar's Fabric: what a cloth is made of and how stiffly it bends, for all of its panels at once (set_fabric), how final renders draw it
(set_cloth_finish, set_garment_trim), and when its buttons or zipper open (set_closure)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QGridLayout, QLabel

from ..cloth import materials as M
from .widgets import PropPanel

FABRIC_TIP = "What the cloth is made of: its weight, stretch, friction and how it folds"
STIFF_TIP = ("How many times its fabric's own stiffness against bending. 1 is the fabric as it is; 100 to 1000 holds its shape "
             "in wide folds, 0.1 hangs softer")  # fmt: skip


def panel(win, name: str, g=None) -> PropPanel:
    """``g``: the garment as the caller found it (the command thread may take it off the scene meanwhile)."""
    from .main_window import ScrubSpinBox

    panels = (g or next(g for g in win.engine.scene.garments if g.name == name)).panels
    fabrics, stiff = {p.material for p in panels}, {p.stiffness for p in panels}
    box = PropPanel("Fabric")
    grid = QGridLayout()
    grid.setHorizontalSpacing(8)
    grid.setVerticalSpacing(4)
    grid.setColumnStretch(1, 1)

    pick = QComboBox()
    pick.setAccessibleName("Fabric")
    if len(fabrics) > 1:
        pick.addItem("Several", None)
    for m in M.SHEETS:
        pick.addItem(m.replace("_", " ").capitalize(), m)
    pick.setCurrentIndex(0 if len(fabrics) > 1 else pick.findData(next(iter(fabrics))))
    pick.activated.connect(lambda _i: _send(win, name, material=pick.currentData())
                           if pick.currentData() and {pick.currentData()} != fabrics else None)  # fmt: skip

    s = ScrubSpinBox()
    s.setRange(0.01, 1000.0)
    s.setDecimals(2)
    s.setSingleStep(0.1)
    s.setValue(max(stiff))
    s.setSuffix(" ×")
    s.setButtonSymbols(ScrubSpinBox.ButtonSymbols.NoButtons)
    s.setAlignment(Qt.AlignmentFlag.AlignCenter)
    s.setAccessibleName("Stiffness")
    was = s.value()
    s.editingFinished.connect(lambda: _send(win, name, stiffness=s.value()) if s.value() != was else None)

    for row, (word, tip, w) in enumerate((("Fabric", FABRIC_TIP, pick), ("Stiffness", STIFF_TIP, s))):
        lab = QLabel(word)
        lab.setObjectName("fieldLabel")
        lab.setToolTip(tip)
        w.setToolTip(tip)
        grid.addWidget(lab, row, 0)
        grid.addWidget(w, row, 1)
    box.body_layout.addLayout(grid)
    return box


def finish_panel(win, name: str, g=None) -> PropPanel:
    """Solidify, Subdivision Surface and stitches, as final renders draw them."""
    from .main_window import ScrubSpinBox

    g = g or next(g for g in win.engine.scene.garments if g.name == name)
    box = PropPanel("Final Render")
    grid = QGridLayout()
    grid.setHorizontalSpacing(8)
    grid.setVerticalSpacing(4)
    grid.setColumnStretch(1, 1)

    def tick(word: str, on: bool, tip: str, key: str) -> QCheckBox:
        t = QCheckBox(word)
        t.setAccessibleName(word)
        t.setToolTip(tip)
        t.setChecked(on)
        t.toggled.connect(lambda v: win.send("set_cloth_finish", garment=name, **{key: v}))
        return t

    def number(word: str, value: float, lo: float, hi: float, decimals: int, step: float, tip: str, send, suffix: str = "",
               command: str = "set_cloth_finish") -> ScrubSpinBox:  # fmt: skip
        s = ScrubSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(decimals)
        s.setSingleStep(step)
        s.setValue(value)
        s.setSuffix(suffix)
        s.setButtonSymbols(ScrubSpinBox.ButtonSymbols.NoButtons)
        s.setAlignment(Qt.AlignmentFlag.AlignCenter)
        s.setAccessibleName(word)
        s.setToolTip(tip)
        last = [s.value()]

        def done() -> None:
            if s.value() != last[0]:
                last[0] = s.value()
                win.send(command, garment=name, **send(s.value()))

        s.editingFinished.connect(done)
        return s

    solid = tick("Solidify", g.solidify, "Gives the cloth its thickness", "solidify")
    thick = number("Thickness", g.solid_thickness * 1000, 0.0, 50.0, 1, 0.1, "0 is the fabric's own thickness",
                   lambda v: {"thickness": v / 1000}, " mm")  # fmt: skip
    thick.setSpecialValueText("Fabric's own")
    offset = number("Offset", g.solid_offset, -1.0, 1.0, 2, 0.1, "Where the thickness goes: -1 inwards, 0 to both sides, 1 outwards",
                    lambda v: {"offset": v})  # fmt: skip
    rim = tick("Rim", g.solid_rim, "Closes the hems with a rolled edge", "rim")
    levels = number("Subdivisions", g.subdivisions, 0, 4, 0, 1, "How often each triangle is split and smoothed",
                    lambda v: {"subdivisions": int(v)})  # fmt: skip
    stitches = tick("Stitches", g.render_stitches, "Draws the topstitching on the seams as thread", "stitches")
    for w in (thick, offset, rim):
        w.setEnabled(g.solidify)
        solid.toggled.connect(w.setEnabled)
    grid.addWidget(solid, 0, 0, 1, 2)
    for row, (word, w) in enumerate((("Thickness", thick), ("Offset", offset)), 1):
        lab = QLabel(word)
        lab.setObjectName("fieldLabel")
        grid.addWidget(lab, row, 0)
        grid.addWidget(w, row, 1)
    grid.addWidget(rim, 3, 1)
    lab = QLabel("Subdivisions")
    lab.setObjectName("fieldLabel")
    grid.addWidget(lab, 4, 0)
    grid.addWidget(levels, 4, 1)
    grid.addWidget(stitches, 5, 0, 1, 2)
    quilt = number("Quilting", g.quilt["spacing"] * 1000 if g.quilt else 0.0, 0.0, 100.0, 0, 5, "How wide the padded channels are; 0 is none",
                   lambda v: {"quilting": 0.0 if v < 7.5 else max(v, 15.0) / 1000}, " mm", "set_garment_trim")  # fmt: skip
    quilt.setSpecialValueText("None")
    now = g.bindings[0] if g.bindings else None
    tape = QComboBox()
    tape.setAccessibleName("Binding")
    tape.setToolTip("A tape folded over every open edge")
    tape.addItem("None", "none")
    for m in (m for m, f in M.SHEETS.items() if not f.lock):
        tape.addItem(m.replace("_", " ").capitalize(), m)
    tape.setCurrentIndex(max(tape.findData(now["material"]), 0) if now else 0)
    tape.activated.connect(lambda _i: win.send("set_garment_trim", garment=name, binding=tape.currentData()))
    wide = number("Binding Width", now["width"] * 1000 if now else 12.0, 4.0, 40.0, 0, 1, "How far the tape reaches onto the cloth",
                  lambda v: {"binding_width": v / 1000}, " mm", "set_garment_trim")  # fmt: skip
    wide.setEnabled(now is not None)
    rows = [("Quilting", quilt), ("Binding", tape), ("Binding Width", wide)]
    if any(M.sheet(p.material).lock for p in g.panels):  # chainmail: rings instead of a sheet
        from ..cloth import mail

        size = {"inner": mail.INNER, "wire": mail.WIRE, **(g.rings or {})}
        hole = number("Ring Size", size["inner"] * 1000, 3.0, 60.0, 1, 0.5, "The hole of one ring, across. 4 to 12 times its wire",
                      lambda v: {"ring_inner": v / 1000}, " mm", "set_garment_trim")  # fmt: skip
        wire = number("Ring Wire", size["wire"] * 1000, 0.3, 10.0, 2, 0.1, "How thick the wire of a ring is",
                      lambda v: {"ring_wire": v / 1000}, " mm", "set_garment_trim")  # fmt: skip
        rows = [("Ring Size", hole), ("Ring Wire", wire), *rows[1:]]
        for w in (solid, thick, offset, rim, stitches):
            w.setEnabled(False)
            w.setToolTip("Chainmail is drawn as its rings")
    for row, (word, w) in enumerate(rows, 6):
        lab = QLabel(word)
        lab.setObjectName("fieldLabel")
        grid.addWidget(lab, row, 0)
        grid.addWidget(w, row, 1)
    box.body_layout.addLayout(grid)
    return box


def closures_panel(win, name: str, g=None) -> PropPanel | None:
    """When the garment's buttons and zippers open and close, in frames of the shot. None: it has none."""
    from .main_window import ScrubSpinBox

    scene = win.engine.scene
    g = g or next(g for g in scene.garments if g.name == name)
    if not g.closures:
        return None
    fps = float(scene.settings.fps)
    box = PropPanel("Buttons and Zippers")
    for c in g.closures:
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 1)
        first = QComboBox()
        first.setAccessibleName("Opens From")
        first.setToolTip("The end that opens first; closing runs the other way")
        first.addItem("Top", "top")
        first.addItem("Bottom", "bottom")
        first.setCurrentIndex(first.findData(c.get("first", "top")))
        rows = {}
        for r, (word, key, tip) in enumerate((("Opens", "opens", "Opens in the shot, between these frames"),
                                              ("Closes", "closes", "Closes in the shot, between these frames"))):  # fmt: skip
            t = QCheckBox(word)
            t.setAccessibleName(f"{c['kind'].capitalize()} {word.lower()}")
            t.setToolTip(tip)
            t.setChecked(bool(c.get(key)))
            ends = []
            span = c.get(key) or ((1.0, 2.0) if key == "opens" else (3.0, 4.0))
            for w, v in zip(("from", "to"), span, strict=True):
                s = ScrubSpinBox()
                s.setRange(0, 100000)
                s.setDecimals(0)
                s.setValue(round(v * fps))
                s.setPrefix(f"{w} ")
                s.setButtonSymbols(ScrubSpinBox.ButtonSymbols.NoButtons)
                s.setAccessibleName(f"{word} {w} frame")
                s.setToolTip(tip)
                s.setEnabled(t.isChecked())
                ends.append(s)
            rows[key] = (t, ends)
            grid.addWidget(t, r, 0)
            for k, s in enumerate(ends):
                grid.addWidget(s, r, k + 1)

        def send(_v=None, c=c, rows=rows, first=first) -> None:
            what: dict = {k: [e.value() / fps for e in ends] if t.isChecked() else None for k, (t, ends) in rows.items()}
            for v in what.values():
                if v:
                    v[1] = max(v)
            if (what["opens"], what["closes"], first.currentData()) != (c.get("opens"), c.get("closes"), c.get("first", "top")):
                target = win.slider.value()
                win.cancel_cook()
                win.stop()
                win.send("set_closure", garment=name, closure=c["name"], start=first.currentData(), **what)
                win._scene_changed(target)

        for t, ends in rows.values():
            t.toggled.connect(send)
            for s in ends:
                s.editingFinished.connect(send)
        first.activated.connect(send)
        lab = QLabel("Opens From")
        lab.setObjectName("fieldLabel")
        grid.addWidget(lab, 2, 0)
        grid.addWidget(first, 2, 1, 1, 2)
        box.body_layout.addLayout(grid)
    return box


def _send(win, name: str, **what) -> None:
    """The cloth starts over with its new fabric: the old drape is not what it would do."""
    target = win.slider.value()
    win.cancel_cook()
    win.stop()
    win.send("set_fabric", garment=name, **what)
    win._scene_changed(target)


__all__ = ["closures_panel", "finish_panel", "panel"]
