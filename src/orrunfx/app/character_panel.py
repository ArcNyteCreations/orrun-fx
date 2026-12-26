# SPDX-License-Identifier: GPL-3.0-or-later
"""The Character area: pick a character, see what it is made of, or import one."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QToolButton, QVBoxLayout, QWidget

from .icons import pixmap
from .widgets import icon_button


def _label(text: str, name: str = "", wrap: bool = False) -> QLabel:
    lab = QLabel(text)
    if name:
        lab.setObjectName(name)
    lab.setWordWrap(wrap)
    return lab


class CharacterPanel(QWidget):
    """Pick a character, see what it is made of, import one when the scene has none."""

    importRequested = Signal()
    characterPicked = Signal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("panel")
        self.characters: list[dict] = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)

        # character picker and import
        row = QHBoxLayout()
        row.setSpacing(4)
        self.picker = QComboBox()
        self.picker.setToolTip("The character the Poly workspace works on")
        self.picker.currentTextChanged.connect(self._picked)
        row.addWidget(self.picker, 1)
        self.import_btn = icon_button("import", "Import a character package  (Ctrl+I)", self.importRequested.emit)
        row.addWidget(self.import_btn)
        lay.addLayout(row)

        # empty state
        self.empty = QFrame()
        self.empty.setObjectName("emptyState")
        el = QVBoxLayout(self.empty)
        el.setContentsMargins(12, 16, 12, 16)
        el.setSpacing(6)
        ic = QLabel()
        ic.setPixmap(pixmap("outliner_ob_armature", "text.faint", 32))
        ic.setAlignment(Qt.AlignHCenter)
        el.addWidget(ic)
        t = _label("No character in this scene", "title")
        t.setAlignment(Qt.AlignHCenter)
        el.addWidget(t)
        msg = _label("Import a character package: a body that can be posed.", "faint", wrap=True)
        msg.setToolTip("A package folder (its newest version is used), its root .usda, or a shot .usda that "
                       "animates it")
        msg.setAlignment(Qt.AlignHCenter)
        el.addWidget(msg)
        self.empty_btn = QToolButton()
        self.empty_btn.setObjectName("primary")
        self.empty_btn.setText("Import character…")
        self.empty_btn.setCursor(Qt.PointingHandCursor)
        self.empty_btn.clicked.connect(self.importRequested.emit)
        b = QHBoxLayout()
        b.addStretch(1)
        b.addWidget(self.empty_btn)
        b.addStretch(1)
        el.addLayout(b)
        lay.addWidget(self.empty)

        self.core_label = _label("BODY", "section")
        lay.addWidget(self.core_label)
        self.core = QWidget()
        self.core_grid = QGridLayout(self.core)
        self.core_grid.setContentsMargins(0, 0, 0, 0)
        self.core_grid.setHorizontalSpacing(8)
        self.core_grid.setVerticalSpacing(3)
        self.core_grid.setColumnStretch(1, 1)
        lay.addWidget(self.core)

        lay.addStretch(1)
        self.set_characters([])

    # -- data ----------------------------------------------------------------------------------
    @property
    def current(self) -> dict | None:
        name = self.picker.currentText()
        return next((c for c in self.characters if c["name"] == name), None)

    def set_characters(self, characters: list[dict]) -> None:
        """characters: [{name, source, triangles?, frames?, version?, skinned?}] in scene order."""
        self.characters = list(characters)
        keep = self.picker.currentText()
        self.picker.blockSignals(True)
        self.picker.clear()
        self.picker.addItems([c["name"] for c in self.characters])
        names = [c["name"] for c in self.characters]
        self.picker.setCurrentIndex(names.index(keep) if keep in names else 0 if names else -1)
        self.picker.blockSignals(False)
        has = bool(self.characters)
        self.picker.setEnabled(has)
        self.picker.setPlaceholderText("No character")
        self.empty.setVisible(not has)
        for w in (self.core_label, self.core):
            w.setVisible(has)
        self._show_current()

    def _picked(self, name: str) -> None:
        self._show_current()
        if name:
            self.characterPicked.emit(name)

    def _show_current(self) -> None:
        c = self.current
        if c is None:
            self._core_rows([])
            return
        tris, frames = c.get("triangles"), c.get("frames")
        mesh = f"{tris:,} triangles" + (f", {frames} frames" if frames and frames > 1 else "") if tris else "posed at each frame"
        src = c.get("source", "")
        name = Path(src).name or ("not published yet" if c.get("core") else "inline mesh")
        rows = [("Package", name, src), ("Mesh", mesh, "")]
        if c.get("tier"):
            rows.append(("Tier", c["tier"].capitalize(), ""))
        if c.get("version"):
            rows.append(("Version", str(c["version"]), ""))
        rows.append(("Motion", "skinned through the shot" if c.get("skinned") else "rest pose", ""))
        self._core_rows(rows)

    def _core_rows(self, rows) -> None:
        while self.core_grid.count():
            w = self.core_grid.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        for i, (k, v, tip) in enumerate(rows):
            lab = _label(k, "fieldLabel")
            lab.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.core_grid.addWidget(lab, i, 0)
            val = _label(v)
            val.setToolTip(tip or v)
            self.core_grid.addWidget(val, i, 1)
