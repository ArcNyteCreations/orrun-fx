# SPDX-License-Identifier: GPL-3.0-or-later
"""The Lighting page's Night tab: the moons (any number, each its own size, colour, phase, surface and light), the stars and
the milky band, and the real sky of a place and a time (docs/plans/night-sky-and-move.md). Every change is one lighting
command, so one undo step. The picked moon has a handle in the view (night_handles.py)."""

from __future__ import annotations

import math

from PySide6.QtCore import QDate, Qt, QTime
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDateEdit,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTimeEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..core.lighting_commands import MOON_LIMITS, NIGHT_LIMITS
from ..look import MOON_SURFACES, STAR_CATALOGS
from .widgets import PropPanel, pick_colour

SURFACES = dict(zip(MOON_SURFACES, ("Our Moon (NASA)", "Cratered", "Smooth", "Banded", "Ice", "Lava"), strict=True))
CATALOGS = dict(zip(STAR_CATALOGS, ("Procedural", "Earth's real stars"), strict=True))

# (key, label, step, decimals, suffix, tip); the limits are the command's own
MOON_FIELDS = (
    ("size", "Size", 0.1, 2, "°", "How wide it looks. Ours is 0.52; 10 and more fills the sky"),
    ("phase", "Phase", 0.01, 3, "", "0 new, 0.25 the right half lit, 0.5 full, 0.75 the left half, 1 new again"),
    ("tilt", "Tilt", 5.0, 1, "°", "Turns the lit side round"),
    ("azimuth", "Direction", 1.0, 2, "°", "Where it stands round the horizon, or drag it in the view"),
    ("elevation", "Height", 1.0, 2, "°", "How high it stands over the horizon, or drag it in the view"),
    ("light", "Light", 0.1, 3, "", "How much light it throws on the scene (W/m²): 3 is a full key light, 0 none"),
    ("brightness", "Brightness", 0.1, 2, "", "How bright its face is drawn. The light it throws has its own setting"),
    ("glow", "Glow", 0.05, 2, "", "The soft halo round it"),
    ("glow_size", "Glow Size", 0.5, 2, "°", "How wide the halo is"),
    ("dark_side", "Dark Side", 0.01, 3, "", "How much of the part in shadow shows"),
    ("contrast", "Contrast", 0.05, 2, "", "How strong the marks on its face are"),
    ("relief", "Relief", 0.05, 2, "", "How deep its craters and hills look along the edge of the shadow"),
    ("roll", "Roll", 5.0, 1, "°", "Turns its whole face round"),
    ("surface_turn", "Other Side", 5.0, 1, "°", "Turns the globe, to show another side of it"),
    ("seed", "Variant", 1.0, 0, "", "Another surface of the same kind"),
)
STAR_FIELDS = (
    ("density", "Amount", 0.1, 2, "", "How many stars: 1 is a real sky"),
    ("brightness", "Brightness", 0.1, 2, "", "How bright the stars and the milky band are"),
    ("faintest", "Magnitude Limit", 0.5, 1, "", "The faintest star shown: 3 a city, 6 the best the eye does, 8 every one there is"),
    ("size", "Star Size", 0.01, 3, "°", "How wide a star is drawn (never under a pixel)"),
    ("saturation", "Color", 0.1, 2, "", "How strong the stars' colors are"),
    ("twinkle", "Twinkle", 0.05, 2, "", "How much they flicker"),
    ("haze", "Haze", 0.05, 2, "", "How much the air dims and reddens what is low"),
    ("turn", "Sky Rotation", 5.0, 1, "°", "Turns the whole sky round its pole, as the hours do"),
    ("turn_speed", "Rotation Speed", 0.01, 4, "°/s", "How fast the sky turns while the shot plays. The real one does 0.0042"),
    ("latitude", "Latitude", 1.0, 2, "°", "How high the pole stands: 90 at the north pole, 0 at the equator"),
    ("seed", "Variant", 1.0, 0, "", "Another invented sky"),
)
BAND_FIELDS = (
    ("milky_way", "Milky Way", 0.1, 2, "", "How bright the band is; 0 takes it away"),
    ("milky_way_dust", "Dust", 0.1, 2, "", "The dark lanes in it"),
    ("milky_way_tilt", "Milky Way Tilt", 5.0, 1, "°", "How steep it stands (an invented sky)"),
    ("milky_way_turn", "Milky Way Rotation", 5.0, 1, "°", "Where it crosses the sky (an invented sky)"),
)


def _to_screen(rgb) -> QColor:
    """Linear light as the screen's colour (what is over 1 keeps its hue)."""
    top = max(1.0, *(float(c) for c in rgb))
    c = [max(float(x), 0.0) / top for x in rgb]
    return QColor.fromRgbF(*(12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055 for x in c))


def _to_light(c: QColor) -> list[float]:
    return [round(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4, 5) for x in (c.redF(), c.greenF(), c.blueF())]


class Swatch(QToolButton):
    """A colour, linear, as a box to click."""

    def __init__(self, title: str, tip: str, changed):
        super().__init__()
        self.setFixedSize(34, 22)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(tip)
        self.setAccessibleName(title)
        self.setObjectName("nightSwatch")
        self.title, self.changed = title, changed
        self.show_colour((1.0, 1.0, 1.0))
        self.clicked.connect(self.ask)

    def show_colour(self, rgb) -> None:
        self.colour = _to_screen(rgb)
        self.setStyleSheet(f"QToolButton#nightSwatch {{ background: {self.colour.name()}; border: 1px solid rgba(255,255,255,60); "
                           "border-radius: 3px; }")

    def ask(self) -> None:
        self.put(pick_colour(self.colour, self.window(), self.title))

    def put(self, c: QColor) -> None:
        if c.isValid() and c.name() != self.colour.name():
            self.changed(_to_light(c))


def _form(parent: QWidget | None = None) -> QFormLayout:
    """A form whose fields go under their labels where the two don't fit side by side (a wide font, a narrow sidebar)."""
    form = QFormLayout(parent) if parent is not None else QFormLayout()
    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    return form


class NightSky(QWidget):
    """The night's boxes on the World page of ``panel`` (a LightingPanel): the switch, and moons, stars and place while it is on."""

    def __init__(self, panel):
        super().__init__()
        self.panel = panel
        self.moon_name: str | None = None
        self.boxes: dict[tuple[str, str], QDoubleSpinBox] = {}
        self.swatches: dict[tuple[str, str], Swatch] = {}
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)
        sky = PropPanel("Night Sky")
        outer.addWidget(sky)
        self.more = QWidget()
        v = QVBoxLayout(self.more)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(4)
        self.on_box = QCheckBox("Stars and Moons")
        self.on_box.setObjectName("nightOn")
        self.on_box.setToolTip("Stars, a milky band and moons, drawn behind everything on top of the world")
        self.on_box.toggled.connect(lambda on: self._night(enabled=bool(on)))
        sky.body_layout.addWidget(self.on_box)
        v.addWidget(self._moons())
        v.addWidget(self._stars())
        v.addWidget(self._place())
        outer.addWidget(self.more)

    # -- building ----------------------------------------------------------------------------------------------------
    def _rows(self, form: QFormLayout, what: str, rows, limits: dict, send) -> None:
        from ..core.setting_commands import field_default
        from ..look import Moon, Night
        from .lighting_panel import _spin

        for key, label, step, places, suffix, tip in rows:
            lo, hi = limits.get(key, (0, 2**31 - 1))
            b = _spin(lo, hi, step, places, suffix, tip)
            b.setObjectName(f"{what}_{key}")
            b.setAccessibleName(label)
            b.setMinimumWidth(60)
            whole = key == "seed"
            b.valueChanged.connect(lambda x, key=key, whole=whole: send(**{key: int(x) if whole else float(x)}))
            form.addRow(label, b)
            self.panel.win.setting_fields.track_spin(b, None, label, field_default({"moon": Moon, "night": Night}[what], key))
            self.boxes[(what, key)] = b

    def _colour(self, form: QFormLayout, what: str, key: str, label: str, tip: str, send) -> None:
        s = self.swatches[(what, key)] = Swatch(label, tip, lambda rgb: send(**{key: rgb}))
        form.addRow(label, s)

    def _moons(self) -> PropPanel:
        p = PropPanel("Moons")
        self.moon_list = QListWidget()
        self.moon_list.setObjectName("nightMoons")
        self.moon_list.setMaximumHeight(90)
        self.moon_list.currentItemChanged.connect(self._pick)
        p.body_layout.addWidget(self.moon_list)
        row = QHBoxLayout()
        self.add_btn, self.look_btn, self.remove_btn = (QPushButton(t) for t in ("Add", "Bring Into View", "Remove"))
        self.add_btn.setObjectName("nightAddMoon")
        self.add_btn.setToolTip("Put another moon in the sky where you are looking")
        self.add_btn.clicked.connect(lambda: self.panel._send("add_moon", **self.ahead()))
        self.look_btn.setToolTip("Put the picked moon where you are looking")
        self.look_btn.clicked.connect(lambda: self._moon(**self.ahead()))
        self.remove_btn.setObjectName("nightRemoveMoon")
        self.remove_btn.setToolTip("Take the picked moon and its light away")
        self.remove_btn.clicked.connect(lambda: self.moon_name and self.panel._send("remove_moon", name=self.moon_name))
        row.addWidget(self.add_btn)
        row.addWidget(self.remove_btn)
        p.body_layout.addLayout(row)
        self.look_btn.setMinimumWidth(90)
        p.body_layout.addWidget(self.look_btn)
        self.moon_box = QWidget()
        form = _form(self.moon_box)
        form.setContentsMargins(0, 0, 0, 0)
        self.name_edit = QLineEdit()
        self.name_edit.setObjectName("nightMoonName")
        self.name_edit.editingFinished.connect(self._rename)
        form.addRow("Name", self.name_edit)
        self.moon_on = QCheckBox("Visible")
        self.moon_on.setToolTip("Off hides it and its light, and keeps its settings")
        self.moon_on.toggled.connect(lambda on: self._moon(enabled=bool(on)))
        form.addRow("", self.moon_on)
        self.surface = QComboBox()
        self.surface.setObjectName("nightSurface")
        for k, word in SURFACES.items():
            self.surface.addItem(word, k)
        self.surface.setMinimumWidth(90)
        self.surface.setToolTip("What its face looks like. Ours is NASA's map; the others are made up, and Variant gives another")
        self.surface.activated.connect(lambda _i: self._moon(surface=self.surface.currentData()))
        form.addRow("Surface", self.surface)
        self._colour(form, "moon", "color", "Color", "The color of its face", self._moon)
        self._colour(form, "moon", "color2", "Second Color", "Its darker plains, bands, cracks or lava (not on our Moon)", self._moon)
        self._colour(form, "moon", "light_color", "Light Color", "The color of the light it throws on the scene", self._moon)
        self._rows(form, "moon", MOON_FIELDS, MOON_LIMITS, self._moon)
        p.body_layout.addWidget(self.moon_box)
        return p

    def _stars(self) -> PropPanel:
        p = PropPanel("Stars")
        form = _form()
        self.stars_on = QCheckBox("Stars")
        self.stars_on.toggled.connect(lambda on: self._night(stars=bool(on)))
        form.addRow(self.stars_on)
        self.catalog = QComboBox()
        self.catalog.setObjectName("nightCatalog")
        for k, word in CATALOGS.items():
            self.catalog.addItem(word, k)
        self.catalog.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)  # its longest name needn't fit
        self.catalog.setMinimumContentsLength(8)
        self.catalog.setToolTip("A sky of your own world, or the stars we see from Earth")
        self.catalog.activated.connect(lambda _i: self._night(catalog=self.catalog.currentData()))
        form.addRow("Sky", self.catalog)
        self._rows(form, "night", STAR_FIELDS + BAND_FIELDS, NIGHT_LIMITS, self._night)
        self._colour(form, "night", "milky_way_color", "Milky Way Color", "The color of the milky band", self._night)
        self.below = QCheckBox("Below Horizon")
        self.below.setToolTip("For a scene in space, or high up: stars and moons are drawn below as well")
        self.below.toggled.connect(lambda on: self._night(below_horizon=bool(on)))
        form.addRow(self.below)
        self.fade = QCheckBox("Fade in Daylight")
        self.fade.setToolTip("Stars go out as a physical sky's sun comes up")
        self.fade.toggled.connect(lambda on: self._night(fade_in_daylight=bool(on)))
        form.addRow(self.fade)
        p.body_layout.addLayout(form)
        return p

    def _place(self) -> PropPanel:
        from .lighting_panel import _spin

        p = PropPanel("Time and Place", open_=False)
        form = _form()
        self.lat = _spin(-90.0, 90.0, 1.0, 3, "°", "North is positive")
        self.lon = _spin(-180.0, 180.0, 1.0, 3, "°", "East is positive")
        self.lat.setValue(45.0)
        self.date = QDateEdit(QDate.currentDate())
        self.date.setDisplayFormat("yyyy-MM-dd")
        self.date.setDateRange(QDate(1800, 1, 1), QDate(2199, 12, 31))
        self.time = QTimeEdit(QTime(22, 0))
        self.time.setDisplayFormat("HH:mm")
        self.zone = _spin(-14.0, 14.0, 1.0, 2, " h", "How far that clock is ahead of UTC, summer time included (New York in winter: -5)")
        for word, w in (("Latitude", self.lat), ("Longitude", self.lon), ("Date", self.date), ("Clock", self.time), ("Ahead of UTC", self.zone)):
            w.setAccessibleName(word)
            form.addRow(word, w)
        self.place_btn = QPushButton("Apply Sky")
        self.place_btn.setObjectName("nightPlace")
        self.place_btn.setToolTip("The sun, the Moon with its phase, and the stars as they stand there at that moment.\n"
                                  "It replaces the look's lamps and sweep the first time")
        self.place_btn.clicked.connect(self._set_place)
        form.addRow("", self.place_btn)
        p.body_layout.addLayout(form)
        return p

    # -- sending -----------------------------------------------------------------------------------------------------
    def _night(self, **values) -> None:
        self.panel._send("set_lighting", night=values)

    def _moon(self, **values) -> None:
        if self.moon_name:
            self.panel._send("set_moon", name=self.moon_name, **values)

    def _set_place(self) -> None:
        self.panel._send("set_sky_time", latitude=self.lat.value(), longitude=self.lon.value(), utc_offset=self.zone.value(),
                         date=self.date.date().toString("yyyy-MM-dd"), time=self.time.time().toString("HH:mm"))

    def _rename(self) -> None:
        new = self.name_edit.text().strip()
        if new and self.moon_name and new != self.moon_name and not self.panel._loading:
            if any(m["name"] == new for m in (self.night() or {}).get("moons", [])):  # taken: it keeps its own
                self.name_edit.setText(self.moon_name)
                self.panel.win.notice(f"There is already a moon named {new}", 4000)
                return
            self.panel._send("set_moon", name=self.moon_name, rename=new)
            self.moon_name = new

    def ahead(self) -> dict:
        """The middle of the view as a place in the sky, a little over the horizon at least."""
        f = self.panel.win.viewport.camera.basis()[0]
        el = math.degrees(math.asin(max(-1.0, min(1.0, float(f[2])))))
        return {"azimuth": round(math.degrees(math.atan2(float(f[0]), float(f[1]))), 2), "elevation": round(max(el, 5.0), 2)}

    # -- showing -----------------------------------------------------------------------------------------------------
    def night(self) -> dict | None:
        return self.panel.lighting().get("night")

    def moon(self) -> dict | None:
        """The picked moon's settings."""
        return next((m for m in (self.night() or {}).get("moons", []) if m["name"] == self.moon_name), None)

    def _pick(self, item, _prev=None) -> None:
        if self.panel._loading:
            return
        self.moon_name = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        self.panel._loading = True
        try:
            self._show_moon()
        finally:
            self.panel._loading = False
        self.panel.win._refresh_handles()

    def reload(self) -> None:
        """Show the scene's night (the panel is loading: nothing is sent)."""
        from ..look import Night

        n = self.night()
        self.on_box.setChecked(bool(n and n.get("enabled", True)))
        self.more.setVisible(self.on_box.isChecked())
        plain = Night()
        value = lambda k: (n or {}).get(k, getattr(plain, k))  # noqa: E731
        moons = (n or {}).get("moons", [])
        names = [m["name"] for m in moons]
        before = [self.moon_list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.moon_list.count())]
        new = [x for x in names if x not in before]
        if names != before:
            self.moon_list.clear()
            for x in names:
                it = QListWidgetItem(x)
                it.setData(Qt.ItemDataRole.UserRole, x)
                self.moon_list.addItem(it)
        if len(new) == 1 and before:  # the one just added is picked
            self.moon_name = new[0]
        if self.moon_name not in names:
            self.moon_name = names[0] if names else None
        if self.moon_name:
            self.moon_list.setCurrentRow(names.index(self.moon_name))
        for (what, key), b in self.boxes.items():
            if what == "night":
                b.setValue(float(value(key)))
        for w, k in ((self.stars_on, "stars"), (self.below, "below_horizon"), (self.fade, "fade_in_daylight")):
            w.setChecked(bool(value(k)))
        self.catalog.setCurrentIndex(max(0, self.catalog.findData(value("catalog"))))
        self.swatches[("night", "milky_way_color")].show_colour(value("milky_way_color"))
        for k in ("milky_way_tilt", "milky_way_turn", "seed", "density"):
            self.boxes[("night", k)].setEnabled(value("catalog") == "invented")
        self._show_moon()

    def _show_moon(self) -> None:
        m = self.moon()
        self.moon_box.setVisible(m is not None)
        self.remove_btn.setEnabled(m is not None)
        self.look_btn.setEnabled(m is not None)
        if m is None:
            return
        self.name_edit.setText(m["name"])
        self.moon_on.setChecked(bool(m["enabled"]))
        self.surface.setCurrentIndex(max(0, self.surface.findData(m["surface"])))
        for (what, key), b in self.boxes.items():
            if what == "moon":
                b.setValue(float(m[key]))
        for (what, key), s in self.swatches.items():
            if what == "moon":
                s.show_colour(m[key])
        self.swatches[("moon", "color2")].setEnabled(m["surface"] != "moon")
        self.boxes[("moon", "seed")].setEnabled(m["surface"] != "moon")


__all__ = ["NightSky"]
