# SPDX-License-Identifier: GPL-3.0-or-later
"""The Light verb's panel (docs/plans/lighting.md, "App"): the preset window, the shot's lamps, its world and its
exposure. Every change is one lighting command (core/lighting_commands.py), so it is one undo step and agents see
the same thing in the Activity list.

Tabs (the bible's tabbed trays): Presets (Studio, Outdoor, Dramatic, Stylized: a click lights the shot around the
selected object, or the whole scene), Lamps (the list, Add, and the selected lamp's Blender settings), World (sky,
HDRI, gradient or a flat colour, the sweep), Night (moons, stars: night_panel.py) and Camera (exposure and the view transform).
"""

from __future__ import annotations

import math

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..core import render_options as RO
from ..core.attach import LIGHT
from ..core.params import choice_name
from ..core.setting_commands import MISSING
from .loose_objects import light_word
from .night_panel import Swatch
from .lamp_controls import LampControls, SoloRow
from .person_panel import SidebarTabs
from .slider_field import slider
from .widgets import PropPanel, card, page_of

MY_PRESETS = "My Presets"
LAMP_KINDS = ("area", "spot", "point", "sun")
LAMP_DEFAULTS = {"exposure": 0.0, "temperature": 6500.0, "size": 0.25, "size_y": 0.0, "spread": 180.0, "spot_angle": 45.0, "spot_blend": 0.15}
SHAPES = ("square", "rectangle", "disk", "ellipse")
WORLD_KINDS = ("sky", "hdri", "gradient", "const")
WORLD_NAMES = {"sky": "Sky Texture", "hdri": "HDRI", "gradient": "Gradient", "const": "Background Color"}

# lamp fields the Lamps tab edits: (key, label, lo, hi, step, decimals, suffix, kinds it applies to, tip)
LAMP_FIELDS = (
    ("temperature", "Temperature", 800.0, 20000.0, 100.0, 0, " K", LAMP_KINDS,
     "Color temperature (with Use Temperature on): 2700 K tungsten, 5600 K daylight, 6500 K D65"),
    ("power", "Power", 0.0, 1.0e7, 1.0, 2, " W", LAMP_KINDS, "Watts (a sun: W/m^2, its strength), as in Blender"),
    ("exposure", "Exposure", -32.0, 32.0, 0.1, 2, " EV", LAMP_KINDS, "Each stop doubles the lamp (Blender's exposure)"),
    ("size", "Size", 0.0, 1000.0, 0.05, 3, " m", ("area", "spot", "point"),
     "Area: its edge (X); spot and point: the bulb's radius. Bigger = softer shadows"),
    ("size_y", "Size Y", 0.0, 1000.0, 0.05, 3, " m", ("area",), "A rectangle's or ellipse's second edge"),
    ("spread", "Spread", 1.0, 180.0, 1.0, 1, "°", ("area",),
     "How wide an area light throws: 180 a bare panel, small = a softbox with a grid (Blender's Spread)"),
    ("spot_angle", "Spot Size", 1.0, 180.0, 1.0, 1, "°", ("spot",), "The cone's full angle"),
    ("spot_blend", "Blend", 0.0, 1.0, 0.05, 2, "", ("spot",), "How soft the cone's edge is"),
)

BEAM = ("size", "size_y", "spread", "spot_angle", "spot_blend")  # these stand in the Beam Shape box
SLIDES = {"exposure": (-10.0, 10.0), "temperature": (1500.0, 12000.0), "size": (0.0, 5.0), "size_y": (0.0, 5.0), "spread": (1.0, 180.0),
          "spot_angle": (1.0, 180.0), "spot_blend": (0.0, 1.0)}


def _spin(lo: float, hi: float, step: float, decimals: int, suffix: str = "", tip: str = "") -> QDoubleSpinBox:
    from .main_window import ScrubSpinBox

    b = ScrubSpinBox()
    b.send_once = True  # a drag is one command, when it ends
    b.setRange(lo, hi)
    b.setSingleStep(step)
    b.setDecimals(decimals)
    b.setSuffix(suffix)
    b.setToolTip(tip)
    b.setKeyboardTracking(False)  # one command when the number is done, not one per digit
    b.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
    return b


def turn_of(direction) -> tuple[float, float]:
    """Blender's Rotation X and Z, in degrees, of a light that shines this way (at 0 it points straight down)."""
    x, y, z = (float(v) for v in direction)
    flat = math.hypot(x, y)
    return math.degrees(math.atan2(flat, -z)), math.degrees(math.atan2(-x, y)) if flat > 1e-9 else 0.0


def way_of(tilt: float, turn: float) -> list[float]:
    """The way a light shines with this Rotation X and Z."""
    a, b = math.radians(tilt), math.radians(turn)
    return [-math.sin(b) * math.sin(a), math.cos(b) * math.sin(a), -math.cos(a)]


class LightingPanel(QWidget):
    """The Lighting drawer: presets, lamps, world and camera of ``window.engine.scene.lighting``."""

    def __init__(self, window):
        super().__init__(window)
        self.win = window
        self.setObjectName("lightingPanel")
        self._loading = False
        self.light_name: str | None = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("lightingTabs")
        bar = SidebarTabs()
        bar.setStyleSheet("font-size: 12px;")
        self.tabs.setTabBar(bar)
        self.tabs.setUsesScrollButtons(False)
        bar.setExpanding(True)
        lay.addWidget(self.tabs)
        self.tabs.addTab(self._presets_tab(), "Presets")
        self.tabs.addTab(self._lamps_tab(), "Lights")
        from .night_panel import NightSky

        self.night_tab = NightSky(self)
        self._open_next = ""  # the light whose settings open once it is one of the shot's own
        self.world_page = WorldPage(self)  # a page of its own in the sidebar, as in Blender's Properties
        self.tabs.currentChanged.connect(lambda _i: self.win._refresh_handles())  # a lamp's handle, or a moon's

    # -- the engine ------------------------------------------------------------------------------------------------
    def _send(self, command: str, **args) -> None:
        if self._loading:
            return
        self.win.send(command, **args)

    def lighting(self) -> dict:
        try:
            return self.win.engine.get_lighting()
        except Exception:  # noqa: BLE001 - a scene mid-load: show nothing rather than fail the panel
            return {}

    # -- Presets -----------------------------------------------------------------------------------------------
    def _presets_tab(self) -> QWidget:
        from ..look import lighting as LT

        box = PropPanel("Lighting Presets")
        v = box.body_layout
        self.preset_note = QLabel("Lights the selected object, or the whole scene.")
        self.preset_note.setWordWrap(True)
        self.preset_note.setObjectName("faint")
        v.addWidget(self.preset_note)
        self.preset_group = QComboBox()
        self.preset_group.setObjectName("lightingPresetGroup")
        self.preset_group.addItems([*LT.GROUPS, MY_PRESETS])
        self.preset_group.setToolTip("Studio setups, real-world light, epic scenes, magical light, and the ones you saved")
        top = QHBoxLayout()
        top.addWidget(self.preset_group, 1)
        self.save_mine = QPushButton("Save Preset…")
        self.save_mine.setToolTip("Keep this shot's whole lighting under a name, to use in any scene")
        self.save_mine.clicked.connect(lambda: self.save_preset())
        top.addWidget(self.save_mine)
        v.addLayout(top)
        self.preset_view = QCheckBox("Use Preset View Transform")
        self.preset_view.setChecked(True)
        self.preset_view.setToolTip("Studios and skin read best in Standard; skies and epic light in AgX")
        v.addWidget(self.preset_view)
        self.preset_grid = QGridLayout()
        self.preset_grid.setSpacing(4)
        self.preset_grid.setAlignment(Qt.AlignmentFlag.AlignTop)
        holder = QWidget()
        holder.setLayout(self.preset_grid)
        v.addWidget(holder)
        self.preset_buttons: dict[str, QPushButton] = {}
        self.preset_group.currentTextChanged.connect(self._fill_presets)
        self._fill_presets(self.preset_group.currentText())
        return page_of(box)

    def _fill_presets(self, group: str) -> None:
        from ..look import lighting as LT

        while self.preset_grid.count():
            item = self.preset_grid.takeAt(0)
            w = item.widget() if item is not None else None
            if w is not None:
                w.deleteLater()
        self.preset_buttons = {}
        self.preset_view.setEnabled(group != MY_PRESETS)  # one of your own holds its view transform
        if group == MY_PRESETS:
            self._fill_mine()
            return
        for p in LT.presets(group):
            b = QPushButton(choice_name(p.label))
            b.setObjectName(f"lightPreset_{p.name}")
            b.setCheckable(True)
            b.setToolTip(p.about)
            b.clicked.connect(lambda _=False, n=p.name: self.apply_preset(n))
            self.preset_buttons[p.name] = b
        self._lay_out(list(self.preset_buttons.values()))
        self._mark_preset(self.lighting().get("preset", ""))

    HALF = 142  # px: what a button gets with two side by side in the sidebar

    def _lay_out(self, buttons: list[QPushButton]) -> None:
        """Two in a row; one whose name needs more room has a row of its own, so none is cut off at the sidebar's edge."""
        row, col = 0, 0
        for b in buttons:
            b.ensurePolished()
            wide = b.sizeHint().width() > self.HALF
            if wide and col:
                row, col = row + 1, 0
            self.preset_grid.addWidget(b, row, col, 1, 2 if wide else 1)
            b.setMinimumWidth(1)  # a name of the user's own can be longer than the sidebar
            row, col = (row, 1) if not wide and col == 0 else (row + 1, 0)
        for c in (0, 1):
            self.preset_grid.setColumnStretch(c, 1)

    def _fill_mine(self) -> None:
        mine = [p["name"] for p in self.win.engine.list_setting_presets("lighting")["presets"]]
        buttons = []
        for name in mine:
            b = QPushButton(name.replace("&", "&&"))
            b.setObjectName("myLightPreset")
            b.setToolTip("Light the shot with this one. Right-click to delete it")
            b.clicked.connect(lambda _=False, n=name: self.win._graph_edit("apply_setting_preset", name=n))
            b.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            b.customContextMenuRequested.connect(lambda pos, b=b, n=name: self._mine_menu(n).popup(b.mapToGlobal(pos)))
            buttons.append(b)
        self._lay_out(buttons)
        if not mine:
            none = QLabel("None yet. Light the shot, then Save Preset… keeps it here")
            none.setObjectName("faint")
            none.setWordWrap(True)
            self.preset_grid.addWidget(none, 0, 0)

    def _mine_menu(self, name: str) -> QMenu:
        m = QMenu(self)
        m.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        m.addAction("Delete Preset", lambda: self.win.setting_fields.delete_preset(name, "lighting") and self._fill_presets(MY_PRESETS))
        return m

    def save_preset(self, name: str | None = None) -> None:
        """Keep the shot's lighting as one of the user's own presets, and show them."""
        if self.win.setting_fields.save_preset("lighting", "lighting", name):
            if self.preset_group.currentText() == MY_PRESETS:
                self._fill_presets(MY_PRESETS)
            else:
                self.preset_group.setCurrentText(MY_PRESETS)

    def _mark_preset(self, name: str) -> None:
        for n, b in self.preset_buttons.items():
            b.setChecked(n == name)

    def apply_preset(self, name: str) -> None:
        if not self._loading:
            self.win.light_preset(name, self.preset_view.isChecked())

    # -- Lamps ---------------------------------------------------------------------------------------------------
    def _lamps_tab(self) -> QWidget:
        lights = PropPanel("Lights")
        v = lights.body_layout
        self.lamp_list = QListWidget()
        self.lamp_list.setObjectName("lightingLamps")
        self.lamp_list.setMaximumHeight(140)
        self.lamp_list.currentItemChanged.connect(self._pick_lamp)
        v.addWidget(self.lamp_list)
        row = QHBoxLayout()
        self.add_kind = QComboBox()
        self.add_kind.addItems([k.capitalize() for k in LAMP_KINDS])
        self.add_kind.setToolTip("The kind of lamp Add puts in, aimed at the scene's middle")
        add = QPushButton("Add")
        add.setObjectName("lightingAdd")
        add.setToolTip("Add a lamp in front of the shot, aimed at the subject (about 2000 lux on it)")
        add.clicked.connect(lambda: self._send("add_light", kind=self.add_kind.currentText().lower()))
        self.remove_btn = QPushButton("Remove")
        self.remove_btn.setObjectName("lightingRemove")
        self.remove_btn.clicked.connect(self._remove)
        row.addWidget(self.add_kind, 1)
        row.addWidget(add)
        row.addWidget(self.remove_btn)
        v.addLayout(row)
        self.settings_btn = QPushButton("Light Settings")
        self.settings_btn.setObjectName("lightSettings")
        self.settings_btn.setToolTip("Its power, color, size and the rest, on the Object page (or double-click it in the list)")
        self.settings_btn.clicked.connect(self.show_settings)
        self.lamp_list.itemDoubleClicked.connect(lambda _it: self.show_settings())
        v.addWidget(self.settings_btn)
        self.solo = SoloRow(self)
        v.addWidget(self.solo)
        light, form = card("Light")
        self.lamp_form = form
        self.name_edit = QLineEdit()
        self.name_edit.setObjectName("lightingName")
        self.name_edit.editingFinished.connect(self._rename)
        form.addRow("Name", self.name_edit)
        self.enabled_box = QCheckBox("Enabled")
        self.enabled_box.toggled.connect(lambda on: self._set(enabled=bool(on)))
        form.addRow("", self.enabled_box)
        self.kind_combo = QComboBox()
        self.kind_combo.addItems([k.capitalize() for k in LAMP_KINDS])
        self.kind_combo.currentTextChanged.connect(lambda t: self._set(kind=t.lower()))
        form.addRow("Type", self.kind_combo)
        self.color_box = Swatch("Color", "The light's color", lambda rgb: self._set(color=rgb))
        form.addRow("Color", self.color_box)
        self.temp_box = QCheckBox("Use Temperature")
        self.temp_box.toggled.connect(lambda on: self._set(use_temperature=bool(on)))
        form.addRow("", self.temp_box)
        beam, self.beam_form = card("Beam Shape")
        self.shape_combo = QComboBox()
        self.shape_combo.addItems([s.capitalize() for s in SHAPES])
        self.shape_combo.currentTextChanged.connect(lambda t: self._set(shape=t.lower()))
        self.beam_form.addRow("Shape", self.shape_combo)
        self.lamp_boxes: dict[str, QDoubleSpinBox] = {}
        for key, label, lo, hi, step, dec, suffix, _kinds, tip in LAMP_FIELDS:
            b = _spin(lo, hi, step, dec, suffix, tip)
            b.setObjectName(f"lighting_{key}")
            b.valueChanged.connect(lambda val, k=key: self._set(**{k: float(val)}))
            if key in SLIDES:
                slider(b, *SLIDES[key])
            (self.beam_form if key in BEAM else form).addRow(label, b)
            self.win.setting_fields.track_spin(b, None, label, LAMP_DEFAULTS.get(key, MISSING))
            self.lamp_boxes[key] = b
        self.normalize_box = QCheckBox("Normalize")
        self.normalize_box.setToolTip("The lamp gives the same light whatever its size")
        self.normalize_box.toggled.connect(lambda on: self._set(normalize=bool(on)))
        form.addRow("", self.normalize_box)
        place, self.place_form = card("Transform")
        self.place_boxes: dict[tuple[str, int], QDoubleSpinBox] = {}
        for key, i, label in (("position", 0, "Location X"), ("position", 1, "Y"), ("position", 2, "Z"), ("turn", 0, "Rotation X"), ("turn", 1, "Z")):
            where = key == "position"
            b = _spin(-1.0e6, 1.0e6, 0.1 if where else 5.0, 3 if where else 1, " m" if where else "°",
                      "" if where else ("How far it is tilted up from pointing straight down" if i == 0 else "Which way it points, seen from above"))
            b.setObjectName(f"lighting_{key}{('XYZ' if where else 'XZ')[i:i + 1]}")
            b.valueChanged.connect(lambda _v, key=key: self._placed(key))
            self.place_form.addRow(label, b)
            self.place_boxes[(key, i)] = b
        self.follows = QVBoxLayout()  # what the picked lamp aims at
        aim = QWidget()
        aim.setLayout(self.follows)
        self.follows.setContentsMargins(0, 0, 0, 0)
        self.extras = LampControls(self)  # what is on the lamp, what it lights, blockers
        self.lamp_cards = (light, beam, place)
        self.lamp_page = QWidget(self)  # the picked light's own settings: the Object page shows them
        col = QVBoxLayout(self.lamp_page)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(4)
        for b in (place, light, beam, aim, self.extras):
            col.addWidget(b)
        self.lamp_page.hide()
        return page_of(lights)

    def show_settings(self) -> None:
        """Pick the light and open the page with its settings."""
        if not self.light_name:
            return
        if self.win.loose.there(LIGHT + self.light_name):
            self.win.loose.pick(LIGHT + self.light_name)
            return
        own = f"{light_word(self.light_name)} Light"  # the default light: under a name of its own it is one of the shot's lights
        self._open_next = own
        self._send("set_light", name=self.light_name, rename=own)
        self.light_name = own

    def _lamp(self) -> dict | None:
        for li in self.lighting().get("lights", []):
            if li.get("name") == self.light_name:
                return li
        return None

    def _pick_lamp(self, item, _prev=None) -> None:
        if self._loading:  # reload refills the list: the pick stays (reload restores the row)
            return
        self.light_name = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        self._show_lamp()
        refresh = getattr(self.win, "_refresh_handles", None)
        if callable(refresh):  # the picked lamp gets the stage's handle
            refresh()

    def _show_lamp(self) -> None:
        li = self._lamp()
        was, self._loading = self._loading, True  # reload calls this with _loading already set: keep it
        try:
            on = li is not None
            self.extras.show_lamp(li)
            self.solo.show_state()
            for w in (self.name_edit, self.enabled_box, self.kind_combo, self.color_box, self.temp_box,
                      self.shape_combo, self.normalize_box, self.remove_btn, self.settings_btn, *self.lamp_boxes.values(), *self.place_boxes.values()):
                w.setEnabled(on)
            for card_ in self.lamp_cards:
                card_.setVisible(on)
            if li is None:
                return
            kind = li.get("kind", "area")
            self.name_edit.setText(light_word(li.get("name", "")))
            self.enabled_box.setChecked(bool(li.get("enabled", True)))
            self.kind_combo.setCurrentText(kind.capitalize())
            self.color_box.show_colour(li.get("color", (1, 1, 1)))
            self.temp_box.setChecked(bool(li.get("use_temperature", False)))
            self.shape_combo.setCurrentText(str(li.get("shape", "square")).capitalize())
            self.beam_form.setRowVisible(self.shape_combo, kind == "area")
            self.lamp_cards[1].setVisible(kind != "sun")
            self.normalize_box.setChecked(bool(li.get("normalize", True)))
            for key, _label, _lo, _hi, _step, _dec, _suffix, kinds, _tip in LAMP_FIELDS:
                b = self.lamp_boxes[key]
                b.setValue(float(li.get(key, b.minimum())))
                (self.beam_form if key in BEAM else self.lamp_form).setRowVisible(b, kind in kinds)
            self.lamp_form.setRowVisible(self.lamp_boxes["temperature"], self.temp_box.isChecked())
            self.beam_form.setRowVisible(self.lamp_boxes["size_y"], kind == "area" and li.get("shape", "square") in ("rectangle", "ellipse"))
            power = self.lamp_boxes["power"]
            power.setSuffix(" W/m²" if kind == "sun" else " W")
            if isinstance(name := self.lamp_form.labelForField(power), QLabel):
                name.setText("Strength" if kind == "sun" else "Power")
            for key, now in (("position", li.get("position", (0, 0, 0))), ("turn", turn_of(li.get("direction", (0, 0, -1))))):
                boxes = [self.place_boxes[(key, i)] for i in range(len(now))]
                if key == "turn" and math.dist(way_of(*(b.value() for b in boxes)), li.get("direction", (0, 0, -1))) < 2e-3:
                    now = [b.value() for b in boxes]  # the same way said with other angles: past straight down it keeps on turning
                for b, v in zip(boxes, now, strict=True):
                    b.setValue(float(v))
                    self.place_form.setRowVisible(b, kind != "sun" if key == "position" else kind != "point")
        finally:
            self._loading = was
            self._show_constraints()

    def _placed(self, key: str) -> None:
        now = [b.value() for (k, _i), b in self.place_boxes.items() if k == key]
        self._set(**({"position": now} if key == "position" else {"direction": way_of(*now)}))

    def _show_constraints(self) -> None:
        from .constraint_panel import panel

        while (it := self.follows.takeAt(0)) is not None:
            if (w := it.widget()) is not None:
                w.hide()
                w.deleteLater()
        box = panel(self.win, LIGHT + self.light_name) if self.light_name and hasattr(self.win, "ops") else None
        if box is not None:
            self.follows.addWidget(box)

    def _set(self, **values) -> None:
        if self.light_name and not self._loading:
            self._send("set_light", name=self.light_name, **values)

    def _rename(self) -> None:
        new = self.name_edit.text().strip()
        if new and self.light_name and new not in (self.light_name, light_word(self.light_name)) and not self._loading:
            self._send("set_light", name=self.light_name, rename=new)
            self.light_name = new

    def _remove(self) -> None:
        if self.light_name:
            self._send("remove_light", name=self.light_name)

    # -- World ---------------------------------------------------------------------------------------------------
    def _world_tab(self) -> QWidget:
        from ..look import lighting as LT

        surface, form = card("Surface")
        self.sky_card, sky = card("Sky Texture")
        self.world_form = form
        self.world_kind = QComboBox()
        self.world_kind.setObjectName("lightingWorld")
        self.world_kind.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.world_kind.setMinimumContentsLength(8)  # the page stays as narrow as the sidebar, however wide the letters are
        for k in WORLD_KINDS:
            self.world_kind.addItem(WORLD_NAMES[k], k)
        self.world_kind.currentIndexChanged.connect(lambda _i: self._world_kind())
        form.addRow("Type", self.world_kind)
        self.world_strength = _spin(0.0, 1.0e6, 0.1, 3, "", "How bright the world is")
        self.world_strength.valueChanged.connect(lambda v: self._world(strength=float(v)))
        form.addRow("Strength", self.world_strength)
        self.hdri_combo = QComboBox()
        self.hdri_combo.addItems(list(LT.HDRIS))
        self.hdri_combo.setToolTip("Poly Haven skies and studios (CC0), installed by the hdri-set component")
        self.hdri_combo.currentTextChanged.connect(lambda t: self._world(hdri=t))
        form.addRow("HDRI", self.hdri_combo)
        self.world_rotation = _spin(-3600.0, 3600.0, 5.0, 1, "°", "Turns the HDRI around the up axis")
        self.world_rotation.valueChanged.connect(lambda v: self._world(rotation=float(v)))
        form.addRow("Rotation", self.world_rotation)
        self.sun_el = _spin(-90.0, 90.0, 1.0, 1, "°", "The sun's height over the horizon (Blender's Sun Elevation)")
        self.sun_el.valueChanged.connect(lambda v: self._world(sun_elevation=float(v)))
        sky.addRow("Sun Elevation", self.sun_el)
        self.sun_rot = _spin(-3600.0, 3600.0, 5.0, 1, "°", "Where the sun stands around the scene")
        self.sun_rot.valueChanged.connect(lambda v: self._world(sun_rotation=float(v)))
        sky.addRow("Sun Rotation", self.sun_rot)
        self.sun_size = _spin(0.0, 90.0, 0.1, 3, "°", "The sun disc's angle: bigger = softer shadows (0.545 real)")
        self.sun_size.valueChanged.connect(lambda v: self._world(sun_size=float(v)))
        sky.addRow("Sun Size", self.sun_size)
        self.air = _spin(0.0, 10.0, 0.1, 2, "", "Air density (1 = Earth): more is a bluer, hazier sky")
        self.air.valueChanged.connect(lambda v: self._world(air=float(v)))
        sky.addRow("Air", self.air)
        self.aerosol = _spin(0.0, 10.0, 0.1, 2, "", "Dust and haze (1 = Earth): more is a whiter, softer sky")
        self.aerosol.valueChanged.connect(lambda v: self._world(aerosol=float(v)))
        sky.addRow("Aerosols", self.aerosol)
        backdrop, form = card("Backdrop")
        self.sweep_box = QCheckBox("Studio Backdrop")
        self.sweep_box.setObjectName("lightingSweep")
        self.sweep_box.toggled.connect(self._sweep)
        form.addRow("", self.sweep_box)
        self.floor_box = QCheckBox("Floor")
        self.floor_box.setObjectName("lightingFloor")
        self.floor_box.setToolTip(RO.OPTIONS["floor"].spec.help)
        self.floor_box.toggled.connect(lambda on: None if self._loading else self.win.engine.set_render_settings(floor=bool(on)))
        form.addRow("", self.floor_box)
        volume, form = card("Volume")
        self.fog_form = form
        self.fog_box = QCheckBox("Volumetric Fog")
        self.fog_box.setObjectName("lightingFog")
        self.fog_box.toggled.connect(self._fog_on)
        form.addRow(self.fog_box)
        self.fog_vis = _spin(0.01, 1.0e5, 1.0, 2, " m", "How far you can see through the fog: less is thicker")
        self.fog_vis.valueChanged.connect(lambda v: self._fog(visibility=float(v)))
        form.addRow("View Distance", self.fog_vis)
        self.fog_height = _spin(0.0, 1.0e4, 0.1, 2, " m", "Ground fog: it halves every this many meters up (0 = even)")
        self.fog_height.valueChanged.connect(lambda v: self._fog(height=float(v)))
        form.addRow("Fog Height", self.fog_height)
        self.fog_noise = _spin(0.0, 1.0, 0.05, 2, "", "Patchy fog: 0 even, 1 clumps with clear gaps")
        self.fog_noise.valueChanged.connect(lambda v: self._fog(noise=float(v)))
        form.addRow("Noise", self.fog_noise)
        self.fog_g = _spin(-0.95, 0.95, 0.05, 2, "", "Forward scattering: higher makes shafts glow towards the light")
        self.fog_g.valueChanged.connect(lambda v: self._fog(anisotropy=float(v)))
        form.addRow("Anisotropy", self.fog_g)
        self.fog_note = QLabel("Fog shows in the Rendered view and in renders")
        self.fog_note.setObjectName("lightingFogNote")
        self.fog_note.setWordWrap(True)
        form.addRow(self.fog_note)
        for b, name, dv in ((self.world_strength, "Strength", 1.0), (self.world_rotation, "Rotation", 0.0), (self.sun_el, "Sun Elevation", 15.0),
                            (self.sun_rot, "Sun Rotation", 0.0), (self.sun_size, "Sun Size", 0.545), (self.air, "Air", 1.0),
                            (self.aerosol, "Aerosols", 1.0), (self.fog_vis, "View Distance", 30.0), (self.fog_height, "Fog Height", 0.0),
                            (self.fog_noise, "Noise", 0.0), (self.fog_g, "Anisotropy", 0.5)):  # fmt: skip
            self.win.setting_fields.track_spin(b, None, name, dv)
        for b, lo, hi in ((self.world_strength, 0.0, 5.0), (self.world_rotation, -180.0, 180.0), (self.sun_el, -10.0, 90.0), (self.sun_rot, -180.0, 180.0),
                          (self.sun_size, 0.0, 10.0), (self.air, 0.0, 5.0), (self.aerosol, 0.0, 5.0), (self.fog_vis, 0.01, 200.0),
                          (self.fog_height, 0.0, 20.0), (self.fog_g, -0.95, 0.95)):
            slider(b, lo, hi)
        return page_of(surface, self.sky_card, volume, self.night_tab, backdrop)

    def say_where_fog_shows(self) -> None:
        self.fog_note.setVisible(self.fog_box.isChecked() and self.win.viewport.shading != "rendered")

    def _fog_on(self, on: bool) -> None:
        if self._loading:
            return
        if on:
            self._send("set_lighting", atmosphere={})
        else:
            self._send("set_lighting", no_atmosphere=True)

    def _fog(self, **values) -> None:
        if self._loading or not self.fog_box.isChecked():
            return
        self._send("set_lighting", atmosphere=values)

    def _world_kind(self) -> None:
        kind = self.world_kind.currentData()
        if kind == "hdri" and not self.lighting().get("world", {}).get("hdri"):
            self._world(kind=kind, hdri=self.hdri_combo.currentText())  # the HDRI the combo shows, not none
        else:
            self._world(kind=kind)

    def _world(self, **values) -> None:
        if self._loading:
            return
        self._send("set_lighting", world=values)

    def _sweep(self, on: bool) -> None:
        if self._loading:
            return
        if on:
            self._send("set_lighting", backdrop={})
        else:
            self._send("set_lighting", no_backdrop=True)

    # -- reload --------------------------------------------------------------------------------------------------
    def reload(self) -> None:
        """Show the scene's lighting (after any lighting command, undo, or a loaded scene)."""
        d = self.lighting()
        self._loading = True
        try:
            self._mark_preset(d.get("preset", ""))
            names = [li.get("name", "") for li in d.get("lights", [])]
            self.lamp_list.clear()
            for li in d.get("lights", []):
                it = QListWidgetItem(light_word(str(li.get("name"))))
                it.setData(Qt.ItemDataRole.UserRole, li.get("name"))
                it.setToolTip(f"{str(li.get('kind')).capitalize()} light")
                self.lamp_list.addItem(it)
            if self.light_name not in names:
                self.light_name = names[0] if names else None
            if self.light_name is not None:
                self.lamp_list.setCurrentRow(names.index(self.light_name))
            self.extras.reload(d)
            w = d.get("world", {})
            i = self.world_kind.findData(w.get("kind", "const"))
            self.world_kind.setCurrentIndex(max(i, 0))
            self.world_strength.setValue(float(w.get("strength", 1.0)))
            if w.get("hdri") in [self.hdri_combo.itemText(j) for j in range(self.hdri_combo.count())]:
                self.hdri_combo.setCurrentText(w["hdri"])
            for box, k, dv in ((self.world_rotation, "rotation", 0.0), (self.sun_el, "sun_elevation", 15.0),
                               (self.sun_rot, "sun_rotation", 0.0), (self.sun_size, "sun_size", 0.545),
                               (self.air, "air", 1.0), (self.aerosol, "aerosol", 1.0)):
                box.setValue(float(w.get(k, dv)))
            kind = w.get("kind", "const")
            self.world_form.setRowVisible(self.hdri_combo, kind == "hdri")
            self.world_form.setRowVisible(self.world_rotation, kind == "hdri")
            self.sky_card.setVisible(kind == "sky")
            self.sweep_box.setChecked(bool(d.get("backdrop")))
            self.floor_box.setChecked(bool(RO.of(getattr(self.win.engine.scene, "render", None))["floor"]))
            a = d.get("atmosphere") or {}
            self.fog_box.setChecked(bool(a))
            self.say_where_fog_shows()
            for box in (self.fog_vis, self.fog_height, self.fog_noise, self.fog_g):  # new fog is fitted to the scene, so there is nothing to show yet
                self.fog_form.setRowVisible(box, bool(a))
            for box, k, dv in ((self.fog_vis, "visibility", 30.0), (self.fog_height, "height", 0.0),
                               (self.fog_noise, "noise", 0.0), (self.fog_g, "anisotropy", 0.5)):
                box.setValue(float(a.get(k, dv)))
                box.setEnabled(bool(a))
            self.night_tab.reload()
        finally:
            self._loading = False
        self._show_lamp()
        if self._open_next and self.win.loose.there(LIGHT + self._open_next):
            name, self._open_next = self._open_next, ""
            QTimer.singleShot(0, self, lambda: self.win.loose.pick(LIGHT + name))

    def on_show(self) -> bool:
        return any(w.isVisible() for w in (self, self.lamp_page, self.world_page))

    def showEvent(self, e) -> None:
        self.reload()
        super().showEvent(e)


class WorldPage(QWidget):
    """The sidebar's World: what surrounds the scene (a color, an HDRI, a sky), the night, fog and the backdrop."""

    def __init__(self, panel: LightingPanel):
        super().__init__()
        self.panel = panel
        self.setObjectName("lightingPanel")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(panel._world_tab())

    def showEvent(self, e) -> None:
        self.panel.reload()
        super().showEvent(e)
        QTimer.singleShot(0, self, self.panel.win._refresh_handles)  # a moon's handle comes, and goes with the page

    def hideEvent(self, e) -> None:
        super().hideEvent(e)
        QTimer.singleShot(0, self, self.panel.win._refresh_handles)


__all__ = ["LAMP_FIELDS", "LightingPanel", "WorldPage"]
