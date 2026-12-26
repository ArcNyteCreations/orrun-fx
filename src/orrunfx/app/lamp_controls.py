# SPDX-License-Identifier: GPL-3.0-or-later
"""The Lighting page's Lamps tab, below a lamp's own settings: what is on the lamp (gel, pattern, flaps, photometric file), what
it lights, blockers, light portals and Solo (docs/plans/light-and-render.md). Every change is one lighting command, so one undo
step; Solo belongs to the view and is neither saved nor rendered."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..core.lighting_commands import BLOCKER_LIMITS, LIGHT_LIMITS
from ..look import BLOCKER_KINDS, PATTERNS
from .night_panel import Swatch, _form
from .widgets import PropPanel

PICTURES = "Pictures (*.png *.jpg *.jpeg *.webp *.tif *.tiff *.bmp)"
# (key, which number of it, label, lowest, highest, step, decimals, suffix, tip); lowest None: the command's own limits
PATTERN_FIELDS = (
    ("pattern_distance", None, "Distance", None, None, 0.1, 3, " m", "How far in front of the lamp it stands. Farther falls sharper; 0 puts it on the lamp itself"),
    ("pattern_size", 0, "Width", 0.0, 1.0e3, 0.1, 3, " m", "0: as wide as the light is there"),
    ("pattern_size", 1, "Height", 0.0, 1.0e3, 0.1, 3, " m", "0: as high as the light is there"),
    ("pattern_offset", 0, "Move right", -1.0e3, 1.0e3, 0.05, 3, "", "In shares of its width"),
    ("pattern_offset", 1, "Move up", -1.0e3, 1.0e3, 0.05, 3, "", "In shares of its height"),
    ("pattern_rotation", None, "Rotation", None, None, 5.0, 1, "°", "Turns the pattern"),
    ("pattern_softness", None, "Softness", None, None, 0.05, 2, "", "Blurs it, on top of the softness a large lamp gives"),
    ("pattern_strength", None, "Strength", None, None, 0.05, 2, "", "0 is no pattern, 1 all of it"),
)
FLAP_FIELDS = (
    ("flap_length", None, "Length", None, None, 0.05, 3, " m", "How long the flaps are; 0 takes them off"),
    ("flap_left", None, "Left", None, None, 5.0, 1, "°", "90 wide open, 0 straight ahead, under 0 folded in over the light"),
    ("flap_right", None, "Right", None, None, 5.0, 1, "°", "90 wide open, 0 straight ahead, under 0 folded in over the light"),
    ("flap_top", None, "Top", None, None, 5.0, 1, "°", "90 wide open, 0 straight ahead, under 0 folded in over the light"),
    ("flap_bottom", None, "Bottom", None, None, 5.0, 1, "°", "90 wide open, 0 straight ahead, under 0 folded in over the light"),
    ("roll", None, "Roll", None, None, 5.0, 1, "°", "Turns the lamp with all that is on it"),
)
RAY_FIELDS = (
    ("diffuse", None, "Diffuse", None, None, 0.1, 2, "", "How much it lights dull surfaces (Blender's Diffuse)"),
    ("glossy", None, "Glossy", None, None, 0.1, 2, "", "How much it shows in shiny surfaces; 0 takes its highlights away"),
    ("transmission", None, "Transmission", None, None, 0.1, 2, "", "How much of it comes through see-through things"),
    ("volume", None, "Volume scatter", None, None, 0.1, 2, "", "How much it lights fog and smoke"),
)
BLOCKER_FIELDS = (
    *(("position", i, a, -1.0e6, 1.0e6, 0.1, 3, " m", "Where it stands") for i, a in enumerate(("X", "Y", "Z"))),
    *(("rotation", i, f"Rotation {a}", -3600.0, 3600.0, 5.0, 1, "°", "A flat one lies level at 0, 0, 0") for i, a in enumerate("XYZ")),
    *(("size", i, a, 1.0e-3, 1.0e5, 0.1, 3, " m", "How large it is; depth counts for boxes and spheres") for i, a in enumerate(("Width", "Height", "Depth"))),
    ("density", None, "Density", None, None, 0.05, 2, "", "1 stops all light, 0 none"),
    ("edge", None, "Soft edge", None, None, 0.05, 2, "", "How much of it fades out at its edge"),
)
START = {"pattern_distance": 0.5, "pattern_size": (0.0, 0.0), "pattern_offset": (0.0, 0.0), "pattern_strength": 1.0, "diffuse": 1.0,
         "glossy": 1.0, "transmission": 1.0, "volume": 1.0, "flap_left": 90.0, "flap_right": 90.0, "flap_top": 90.0, "flap_bottom": 90.0}


class LampControls(QWidget):
    """Goes under the lamp form of ``panel`` (a LightingPanel)."""

    def __init__(self, panel):
        super().__init__()
        self.panel = panel
        self.blocker_name: str | None = None
        self.boxes: dict[tuple[str, str, int | None], QDoubleSpinBox] = {}
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 4, 0, 0)
        self.on_lamp = QWidget()
        on = QVBoxLayout(self.on_lamp)
        on.setContentsMargins(0, 0, 0, 0)
        for p in (self._pattern(), self._flaps(), self._rays()):
            on.addWidget(p)
        v.addWidget(self.on_lamp)
        v.addWidget(self._blockers())
        v.addWidget(self._portals())
        v.addStretch(1)

    # -- building ----------------------------------------------------------------------------------------------------
    def _rows(self, form: QFormLayout, what: str, rows, limits: dict, get, send) -> None:
        from .lighting_panel import _spin

        for key, i, label, lo, hi, step, places, suffix, tip in rows:
            if lo is None:
                lo, hi = limits[key]
            b = _spin(lo, hi, step, places, suffix, tip)
            b.setObjectName(f"{what}_{key}" + ("" if i is None else f"_{i}"))
            b.setAccessibleName(label)
            b.setMinimumWidth(60)
            b.valueChanged.connect(lambda x, key=key, i=i: send(**{key: self._one(get(), key, i, float(x))}))
            form.addRow(label, b)
            self.boxes[(what, key, i)] = b

    @staticmethod
    def _one(row: dict | None, key: str, i: int | None, x: float):
        """The setting with its number ``i`` changed (the whole setting when it is one number)."""
        if i is None:
            return x
        v = [float(a) for a in (row or {}).get(key, START.get(key, (0.0, 0.0, 0.0)))]
        v[i] = x
        return v

    def _check(self, text: str, tip: str, name: str, key: str) -> QCheckBox:
        c = QCheckBox(text)
        c.setObjectName(name)
        c.setToolTip(tip)
        c.toggled.connect(lambda on: self.panel._set(**{key: bool(on)}))
        return c

    def _pattern(self) -> PropPanel:
        p = PropPanel("Gel and Pattern", False)
        form = _form()
        self.gel = Swatch("Gel", "A colored sheet in front of the lamp: the light it lets through. White is none", lambda rgb: self.panel._set(gel=rgb))
        form.addRow("Gel", self.gel)
        self.pattern = QComboBox()
        self.pattern.setObjectName("lampPattern")
        self.pattern.setMinimumWidth(90)
        self.pattern.setToolTip("What the light shines through, like a slide: window bars, leaves, or a picture of your own")
        self.pattern.addItem("None", "")
        for k in PATTERNS:
            self.pattern.addItem(k.capitalize(), k)
        self.pattern.addItem("Picture...", None)
        self.pattern.activated.connect(self._pick_pattern)
        form.addRow("Pattern", self.pattern)
        self._rows(form, "lamp", PATTERN_FIELDS, LIGHT_LIMITS, self.panel._lamp, self.panel._set)
        self.invert = self._check("Invert", "Light where it was dark", "lampInvert", "pattern_invert")
        self.repeat = self._check("Repeat", "The pattern goes on for ever; off, there is a dark frame round it", "lampRepeat", "pattern_repeat")
        form.addRow(self.invert)
        form.addRow(self.repeat)
        p.body_layout.addLayout(form)
        return p

    def _flaps(self) -> PropPanel:
        p = PropPanel("Flaps", False)
        form = _form()
        self._rows(form, "lamp", FLAP_FIELDS, LIGHT_LIMITS, self.panel._lamp, self.panel._set)
        p.body_layout.addLayout(form)
        return p

    def _rays(self) -> PropPanel:
        p = PropPanel("What It Lights", False)
        form = _form()
        self._rows(form, "lamp", RAY_FIELDS, LIGHT_LIMITS, self.panel._lamp, self.panel._set)
        self.shadow = self._check("Cast shadow", "Off, its light goes through everything", "lampShadow", "cast_shadow")
        self.camera = self._check("Visible in camera", "The camera sees the lamp itself shine", "lampCamera", "visible_camera")
        self.portal = self._check("Portal", "An area light in a window or door that gives no light of its own: it shows the sky's light the way "
                                  "into a room, which then has less noise", "lampPortal", "portal")
        for c in (self.shadow, self.camera, self.portal):
            form.addRow(c)
        self.ies = QLineEdit()
        self.ies.setObjectName("lampIes")
        self.ies.setToolTip("A photometric file (.ies) of a real lamp: how strongly it shines each way")
        self.ies.editingFinished.connect(lambda: self._put_ies(self.ies.text().strip()))
        self.ies_btn = pick = QPushButton("Browse...")
        pick.setToolTip("Choose a photometric file")
        pick.clicked.connect(self._pick_ies)
        row = QHBoxLayout()
        row.addWidget(self.ies, 1)
        row.addWidget(pick)
        form.addRow("IES file", row)
        p.body_layout.addLayout(form)
        return p

    def _blockers(self) -> PropPanel:
        p = PropPanel("Blockers", False)
        p.toggle.setToolTip("Things that hold light back and are never seen themselves, like flags on a film set")
        self.list = QListWidget()
        self.list.setObjectName("lampBlockers")
        self.list.setMaximumHeight(90)
        self.list.currentItemChanged.connect(self._pick_blocker)
        p.body_layout.addWidget(self.list)
        row = QHBoxLayout()
        self.add_btn, self.remove_btn = QPushButton("Add"), QPushButton("Remove")
        self.add_btn.setObjectName("lampAddBlocker")
        self.add_btn.setToolTip("Put a blocker between the picked lamp and what it lights")
        self.add_btn.clicked.connect(self._add_blocker)
        self.remove_btn.setObjectName("lampRemoveBlocker")
        self.remove_btn.setToolTip("Take the picked blocker away")
        self.remove_btn.clicked.connect(lambda: self.blocker_name and self.panel._send("remove_blocker", name=self.blocker_name))
        row.addWidget(self.add_btn)
        row.addWidget(self.remove_btn)
        p.body_layout.addLayout(row)
        self.blocker_box = QWidget()
        form = _form(self.blocker_box)
        form.setContentsMargins(0, 0, 0, 0)
        self.blocker_on = QCheckBox("On")
        self.blocker_on.toggled.connect(lambda on: self._set_blocker(enabled=bool(on)))
        form.addRow(self.blocker_on)
        self.kind = QComboBox()
        self.kind.setObjectName("lampBlockerKind")
        for k in BLOCKER_KINDS:
            self.kind.addItem(k.capitalize(), k)
        self.kind.activated.connect(lambda _i: self._set_blocker(kind=self.kind.currentData()))
        form.addRow("Kind", self.kind)
        self.works_on = QComboBox()
        self.works_on.setObjectName("lampBlockerLamp")
        self.works_on.setMinimumWidth(90)
        self.works_on.setToolTip("The lamp it holds back. An AI or a script can name several (set_blocker)")
        self.works_on.activated.connect(lambda _i: self._works_on())
        form.addRow("Works on", self.works_on)
        self.tint = Swatch("Tint", "The colour of the light that comes through", lambda rgb: self._set_blocker(color=rgb))
        form.addRow("Tint", self.tint)
        self._rows(form, "blocker", BLOCKER_FIELDS, BLOCKER_LIMITS, self.blocker, self._set_blocker)
        p.body_layout.addWidget(self.blocker_box)
        return p

    def _portals(self) -> PropPanel:
        p = PropPanel("Portals in a Building", False)
        p.toggle.setToolTip("Light portals in the windows and gateways, so that daylight finds its way in: rooms render with less noise")
        row = QHBoxLayout()
        self.building = QComboBox()
        self.building.setObjectName("lampBuilding")
        self.building.setMinimumWidth(90)
        self.building.setToolTip("The building whose openings get them. In a village, pick the building in Village mode first")
        self.portals_btn = QPushButton("Add")
        self.portals_btn.setObjectName("lampAddPortals")
        self.portals_btn.setToolTip("Put a portal in every opening, the largest first; those of an earlier click are replaced")
        self.portals_btn.clicked.connect(self._add_portals)
        row.addWidget(self.building, 1)
        row.addWidget(self.portals_btn)
        p.body_layout.addLayout(row)
        return p

    # -- what a click does ----------------------------------------------------------------------------------------------
    def _pick_pattern(self, _i: int) -> None:
        v = self.pattern.currentData()
        if v is None:
            now = str((self.panel._lamp() or {}).get("pattern", ""))
            v, _ = QFileDialog.getOpenFileName(self, "Choose a pattern", str(Path(now).parent) if now and now not in PATTERNS else "", PICTURES)
            if not v:
                self.show_lamp(self.panel._lamp())
                return
        self.panel._set(pattern=v)

    def _pick_ies(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Choose a photometric file", "", "Photometric files (*.ies *.IES)")
        if f:
            self._put_ies(f)

    def _put_ies(self, path: str) -> None:
        if path != (self.panel._lamp() or {}).get("ies", ""):
            self.panel._set(ies=path)

    def blocker(self) -> dict | None:
        return next((b for b in self.panel.lighting().get("blockers", []) if b["name"] == self.blocker_name), None)

    def _set_blocker(self, **values) -> None:
        if self.blocker_name:
            self.panel._send("set_blocker", name=self.blocker_name, **values)

    def _works_on(self) -> None:
        v = self.works_on.currentData()
        if v is not None:
            self._set_blocker(lights=v)

    def _add_blocker(self) -> None:
        names = {b["name"] for b in self.panel.lighting().get("blockers", [])}
        i = 1
        while (name := f"blocker{i}") in names:
            i += 1
        self.blocker_name = name  # it is the picked one once it is there
        self.panel._send("add_blocker", name=name, light=self.panel.light_name or "")

    def _add_portals(self) -> None:
        if (at := self.building.currentData()) is not None:
            self.panel._send("add_portals", node=at[0], building=at[1])

    def _buildings(self) -> list[tuple[str, tuple[str, str]]]:
        """(what the list says, (node, building)) of what can get portals: Building nodes, and the village's picked building."""
        win = self.panel.win
        nodes = (win.engine.scene.graph or {}).get("nodes") or {}
        out = [(k, (k, "")) for k, n in nodes.items() if n.get("type") == "building"]
        mode = getattr(win, "village_mode", None)
        if mode is not None and mode.picked is not None and mode.node in nodes:
            out.append((f"{mode.picked} in {mode.node}", (mode.node, mode.picked)))
        return out

    def _pick_blocker(self, item, _was=None) -> None:
        if self.panel._loading:
            return
        self.blocker_name = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        self._show_blocker()

    # -- showing what the scene has -------------------------------------------------------------------------------------------
    def _fill(self, what: str, row: dict) -> None:
        for (w, key, i), b in self.boxes.items():
            if w == what:
                v = row.get(key, START.get(key, 0.0))
                b.setValue(float(v if i is None else v[i]))

    def show_lamp(self, li: dict | None) -> None:
        """The picked lamp's settings (LightingPanel calls this with ``_loading`` set)."""
        was, self.panel._loading = self.panel._loading, True
        try:
            self.on_lamp.setEnabled(li is not None)
            li = li or {}
            sun = li.get("kind") == "sun"
            self._fill("lamp", li)
            self.gel.show_colour(li.get("gel", (1.0, 1.0, 1.0)))
            name, last = str(li.get("pattern", "")), self.pattern.count() - 1
            own = bool(name) and name not in PATTERNS
            self.pattern.setItemText(last, Path(name).name if own else "Picture...")
            self.pattern.setCurrentIndex(last if own else self.pattern.findData(name))
            for (w, key, _i), b in self.boxes.items():
                if w == "lamp" and key.startswith("pattern"):
                    b.setEnabled(bool(name))
                elif w == "lamp" and key.startswith("flap") and key != "flap_length":
                    b.setEnabled(float(li.get("flap_length", 0.0)) > 0 and not sun)
                elif w == "lamp" and key == "flap_length":
                    b.setEnabled(not sun)  # (parallel light: nothing near the lamp shapes it)
            for c, key, at in ((self.invert, "pattern_invert", False), (self.repeat, "pattern_repeat", False), (self.shadow, "cast_shadow", True),
                               (self.camera, "visible_camera", False), (self.portal, "portal", False)):
                c.setChecked(bool(li.get(key, at)))
            self.invert.setEnabled(bool(name))
            self.repeat.setEnabled(bool(name))
            self.camera.setEnabled(not sun)
            self.ies.setEnabled(not sun)
            self.ies_btn.setEnabled(not sun)
            self.portal.setEnabled(li.get("kind") == "area")
            self.ies.setText(str(li.get("ies", "")))
        finally:
            self.panel._loading = was

    def reload(self, d: dict) -> None:
        """The blockers of the lighting ``d`` (LightingPanel.reload calls this with ``_loading`` set)."""
        rows = d.get("blockers", [])
        names = [b["name"] for b in rows]
        self.list.clear()
        for b in rows:
            it = QListWidgetItem(b["name"] if b["enabled"] else f"{b['name']}  ·  off")
            it.setData(Qt.ItemDataRole.UserRole, b["name"])
            self.list.addItem(it)
        if self.blocker_name not in names:
            self.blocker_name = names[0] if names else None
        if self.blocker_name:
            self.list.setCurrentRow(names.index(self.blocker_name))
        was = self.building.currentData()
        self.building.clear()
        for text, at in self._buildings():
            self.building.addItem(text, at)
            if at == was:
                self.building.setCurrentIndex(self.building.count() - 1)
        self.portals_btn.setEnabled(self.building.count() > 0)
        self.works_on.clear()
        self.works_on.addItem("Every lamp", [])
        for li in d.get("lights", []):
            self.works_on.addItem(li["name"], [li["name"]])
        self._show_blocker()

    def _show_blocker(self) -> None:
        was, self.panel._loading = self.panel._loading, True
        try:
            b = self.blocker()
            self.blocker_box.setVisible(b is not None)
            self.remove_btn.setEnabled(b is not None)
            if b is None:
                return
            self._fill("blocker", b)
            self.blocker_on.setChecked(b["enabled"])
            self.kind.setCurrentIndex(self.kind.findData(b["kind"]))
            self.tint.show_colour(b["color"])
            while self.works_on.count() and self.works_on.itemData(self.works_on.count() - 1) is None:
                self.works_on.removeItem(self.works_on.count() - 1)
            on = list(b["lights"])
            i = next((i for i in range(self.works_on.count()) if self.works_on.itemData(i) == on), -1)
            if i < 0:  # several lamps, or one that is gone (set by a command)
                self.works_on.addItem(", ".join(on), None)
                i = self.works_on.count() - 1
            self.works_on.setCurrentIndex(i)
        finally:
            self.panel._loading = was


class SoloRow(QWidget):
    """The Solo button under the lamp list, and what it does now in words."""

    def __init__(self, panel):
        super().__init__()
        self.panel = panel
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.button = QPushButton("Solo")
        self.button.setObjectName("lampSolo")
        self.button.setCheckable(True)
        self.button.setToolTip("See the picked lamp alone: every other lamp and the sky go dark in the view. Renders keep them all")
        self.button.clicked.connect(self.click)
        self.says = QLabel()
        self.says.setObjectName("faint")
        self.says.setWordWrap(True)
        row.addWidget(self.button)
        row.addWidget(self.says, 1)

    def click(self) -> None:
        view = self.panel.win.viewport
        view.solo_light = self.panel.light_name if self.button.isChecked() else None
        self.show_state()
        view.update()

    def show_state(self) -> None:
        """After the pick or the lamps changed: Solo follows the pick, and ends when its lamp is gone."""
        view = self.panel.win.viewport
        name = self.panel.light_name
        if getattr(view, "solo_light", None) and view.solo_light != name:
            view.solo_light = name
            view.update()
        on = bool(getattr(view, "solo_light", None))
        self.button.setEnabled(bool(name))
        self.button.setChecked(on)
        self.says.setText("Only this lamp shines in the view" if on else "")


__all__ = ["LampControls", "SoloRow"]
