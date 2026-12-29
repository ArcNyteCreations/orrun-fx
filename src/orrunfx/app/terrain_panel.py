# SPDX-License-Identifier: GPL-3.0-or-later
"""The Terrain board's panel (bible v3 section 7, docs/TERRAIN.md "Terrain board").

From top to bottom, in the order the work goes: what the land is and how far it is worked out (with Cancel), Start (landforms
to pick by their picture, a real place, a survey file), Shape (brushes and lines for the land itself, and paint), Settings
(the few that matter of each part of the land; the rest are in the Lens), Add (sea, water, erosion ...) and Detail (how finely it
is built, export, maps of your own). Every action is one command sent to the worker, so one undo step, and a long one never
holds the window.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, cast

from PySide6.QtCore import QSignalBlocker, QSize, Qt, QTimer
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..core.params import choice_name
from ..core.terrain_commands import ADDS, NEAR_DETAIL, TILE_SIZES
from ..terrain import presets as TP
from .widgets import ChoiceBox, PropPanel
from .widgets import RealSpinBox

DEFAULT_TILE = 0.0  # all of the land
DEFAULT_DETAIL = 0.0  # as fine as suits its size
FINE = [(0.0, "Off"), (0.1, "10 cm"), (0.05, "5 cm"), (0.02, "2 cm"), (0.01, "1 cm")]  # finest cell of the ground round the spot
DEFAULT_FINE = 0.0
EXPORT_FORMATS = ["exr", "obj", "usd"]
STEPS = 1000  # of a slider
PLACES = (("Grand Canyon, Arizona", "36.10, -112.11"), ("Yosemite Valley, California", "37.74, -119.58"), ("Crater Lake, Oregon", "42.94, -122.11"),
          ("Mount Rainier, Washington", "46.85, -121.76"), ("Zion Canyon, Utah", "37.27, -112.95"), ("Maroon Bells, Colorado", "39.07, -106.99"),
          ("Big Sur, California", "36.27, -121.81"))  # fmt: skip
# the settings that matter most of each part of the land, in the order of the graph
COMMON: dict[str, tuple[str, tuple[str, ...]]] = {
    "terrain_macro": ("Terrain", ("seed", "uplift", "uplift_scale", "base_relief", "years", "erodibility", "floors")),
    "terrain_preset": ("Terrain", ("seed",)),
    "terrain_place": ("Elevation Data", ("wide", "upright")),
    "terrain_erode": ("Erosion", ("years", "erodibility", "gravel")),
    "terrain_sculpt": ("Sculpt", ("amount",)),
    "terrain_river": ("River", ("width", "bends", "depth", "floor")),
    "terrain_sea": ("Sea", ("level", "cliffs", "beach", "flip")),
    "terrain_amplify": ("Amplify", ("amplitude", "wavelength")),
    "terrain_strata": ("Strata", ("spacing", "amount")),
    "terrain_noise": ("Noise", ("amplitude", "scale")),
    "terrain_cliffs": ("Cliffs", ("strength", "block", "slope")),
    "terrain_climate": ("Snow", ("snow_line",)),
    "terrain_material": ("Auto Material", ("rock_slope", "grass_line", "grass", "sand")),
    "terrain_colour": ("Colors", ("palette",)),
    "terrain_snow": ("Snow Cover", ("type", "depth")),
    "terrain_cover": ("Ground Cover", ("strength",)),
}


def _metres(v: float) -> str:
    return f"{v / 1000:g} km" if v >= 1000 else f"{v:g} m"


class _Pictures(QListWidget):
    """Pictures with names, side by side: as many as fit, each as wide as there is room for."""

    def __init__(self) -> None:
        super().__init__()
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)  # as tall as all of them: the page scrolls

    def resizeEvent(self, e) -> None:
        w = self.viewport().width() - 2
        cell = w // max(w // 96, 1)
        icon = min(cell - 14, 240)  # 14 and 26: the name and the theme's padding; a cell too small loses the name
        self.setIconSize(QSize(icon, icon * 2 // 3))
        self.setGridSize(QSize(cell, icon * 2 // 3 + 26))
        rows = -(-self.count() // max(w // 96, 1))
        self.setFixedHeight(rows * self.gridSize().height() + 2 * self.frameWidth() + 6)
        super().resizeEvent(e)


class Row:
    """One setting of a node: a slider over its useful range and the number itself (which may go past it)."""

    def __init__(self, panel: TerrainBuildPanel, node: str, param: str, spec, value: float, grid: QGridLayout, row: int):
        self.panel, self.node, self.param, self.spec = panel, node, param, spec
        lo, hi = float(spec.soft_min), float(spec.soft_max)
        self.k = 1e-6 if spec.unit == "yr" and hi > 1e5 else 1.0  # ages in millions of years
        self.lo, self.hi, self.curved = lo, hi, lo >= 0 and hi > 60 * max(lo, 1e-9) and hi > 100  # small numbers need their share of the track
        name = QLabel(spec.label)
        name.setToolTip(spec.help or spec.label)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, STEPS)
        self.slider.setAccessibleName(spec.label)
        self.slider.setToolTip(spec.help or spec.label)
        self.box = RealSpinBox()
        self.box.setRange(float(spec.min) * self.k, float(spec.max) * self.k)
        self.box.setDecimals(int(spec.decimals) if self.k == 1.0 else 2)
        self.box.setSingleStep(float(spec.step) if self.k == 1.0 else 0.1)
        self.box.setSuffix(f" {spec.unit if self.k == 1.0 else 'Myr'}" if spec.unit else "")
        self.box.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.box.setKeyboardTracking(False)
        self.box.setAccessibleName(spec.label)
        self.box.setFixedWidth(102)
        self.slider.setMinimumWidth(40)
        self.show(value)
        self.slider.valueChanged.connect(self._slid)
        self.slider.sliderReleased.connect(self._send)
        self.box.valueChanged.connect(self._typed)
        for i, w in enumerate((name, self.slider, self.box)):
            grid.addWidget(w, row, i)

    def show(self, v: float) -> None:
        if self.slider.isSliderDown() or self.box.hasFocus() and self.box.lineEdit().isModified():
            return
        t = min(max((v - self.lo) / max(self.hi - self.lo, 1e-12), 0.0), 1.0)
        with QSignalBlocker(self.slider), QSignalBlocker(self.box):
            self.slider.setValue(round(STEPS * (t ** (1 / 3) if self.curved else t)))
            self.box.setValue(v * self.k)

    def _slid(self, i: int) -> None:
        t = i / STEPS
        v = self.lo + (self.hi - self.lo) * (t**3 if self.curved else t)
        if v and self.curved:
            v = float(f"{v:.2g}")
        with QSignalBlocker(self.box):
            self.box.setValue(v * self.k)
        if not self.slider.isSliderDown():
            self._send()

    def _typed(self, v: float) -> None:
        self.show(v / self.k)
        self._send()

    def _send(self) -> None:
        v = self.box.value() / self.k
        self.panel.set_param(self.node, self.param, int(round(v)) if self.spec.integer else v)


class TerrainBuildPanel(QWidget):
    """``edit(command, **args)`` queues a scene edit (the window's graph edit: it stops playback and recooks),
    ``send(command, **args)`` any other command; ``watch`` is the window's TerrainWatch (what the map shows). The window sets ``begin`` (go and
    draw on the land), ``inspect`` (show a node in the Lens) and ``cancel``."""

    def __init__(self, edit: Callable[..., None], send: Callable[..., None], watch, parent=None, pen=None):
        super().__init__(parent)
        self.setObjectName("terrainBuild")
        self.edit, self.send, self.watch, self.pen = edit, send, watch, pen
        self.begin: Callable[[], None] = lambda: None
        self.inspect: Callable[[str], None] = lambda _node: None
        self.cancel: Callable[[], None] = lambda: None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        head = QWidget()
        h = QVBoxLayout(head)
        h.setContentsMargins(12, 8, 12, 4)
        h.setSpacing(4)
        self.status = QLabel()
        self.status.setObjectName("terrainStatus")
        self.status.setWordWrap(True)
        h.addWidget(self.status)
        work = QHBoxLayout()
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setMaximumHeight(8)
        self.bar.setAccessibleName("Build Progress")
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setToolTip("Stop working the land out; the quick look stays until the next change")
        self.cancel_btn.clicked.connect(lambda: self.cancel())
        work.addWidget(self.bar, 1)
        work.addWidget(self.cancel_btn)
        h.addLayout(work)
        outer.addWidget(head)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 4, 12, 8)
        lay.setSpacing(8)
        scroll.setWidget(page)
        outer.addWidget(scroll, 1)
        self._start_part(lay)
        self._shape_part(lay)
        self._settings_part(lay)
        self._detail_part(lay)
        lay.addStretch(1)
        self.rested()
        self.timer = QTimer(self)
        self.timer.setInterval(500)
        self.timer.timeout.connect(self.refresh)
        if pen is not None:
            pen.land_width = self.land_width
            pen.changed.connect(self._sync_shape)
        self.refresh()

    # -- the parts -------------------------------------------------------------------------------------------
    def _start_part(self, lay: QVBoxLayout) -> None:
        from ..library.sources import PICTURES

        self.other_btn = QPushButton("Add Landform…")
        self.other_btn.setCheckable(True)
        self.other_btn.setToolTip("Lay another land; what you shaped and painted by hand stays. Undo brings this one back")
        self.other_btn.toggled.connect(lambda _on: self.refresh())
        lay.addWidget(self.other_btn)
        self.start_box = QWidget()
        v = QVBoxLayout(self.start_box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)
        self.galleries: dict[str, _Pictures] = {}
        for i, (group, names) in enumerate(TP.GROUPS.items()):  # under the headings of Add > Terrain
            box = PropPanel(group, i == 0)
            v.addWidget(box)
            self.galleries[group] = g = _Pictures()
            g.setObjectName("landforms")
            g.setAccessibleName(group)
            g.setViewMode(QListView.ViewMode.IconMode)
            g.setResizeMode(QListView.ResizeMode.Adjust)
            g.setMovement(QListView.Movement.Static)
            for name in names:
                f = PICTURES / "terrain" / f"{name}.jpg"
                # loaded whole: an icon made from the file keeps the first size it was drawn at
                it = QListWidgetItem(QIcon(QPixmap(str(f))), choice_name(TP.PRESETS[name]["label"]))
                it.setData(Qt.ItemDataRole.UserRole, name)
                it.setToolTip(TP.PRESETS[name]["help"])
                g.addItem(it)
            g.itemClicked.connect(lambda it: self.start_preset(it.data(Qt.ItemDataRole.UserRole)))
            box.body_layout.addWidget(g)
        place = PropPanel("Elevation Data")
        v.addWidget(place)
        v = place.body_layout
        self.place_box = QComboBox()
        self.place_box.setEditable(True)
        self.place_box.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        for name, at in PLACES:
            self.place_box.addItem(name, at)
        self.place_box.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.place_box.setCurrentIndex(-1)
        cast(QLineEdit, self.place_box.lineEdit()).setPlaceholderText("Latitude, longitude (United States)")
        self.place_box.setToolTip("Two numbers, as a map site gives them, such as 37.74, -119.58. Fetched free from the US Geological Survey")
        row = QHBoxLayout()
        self.wide_box = RealSpinBox()
        self.wide_box.setRange(0.5, 40.0)
        self.wide_box.setValue(8.0)
        self.wide_box.setDecimals(1)
        self.wide_box.setSuffix(" km wide")
        self.wide_box.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.place_btn = QPushButton("Download Terrain")
        self.place_btn.setToolTip("Its true shape and size, from the US Geological Survey (about 10 m between samples)")
        self.place_btn.clicked.connect(lambda: self.start_place())
        self.file_btn = QPushButton("Import Heightfield…")
        self.file_btn.setToolTip("A GeoTIFF of heights you have downloaded, of anywhere")
        self.file_btn.clicked.connect(self._ask_survey)
        v.addWidget(self.place_box)
        row.addWidget(self.wide_box)
        row.addWidget(self.place_btn, 1)
        v.addLayout(row)
        v.addWidget(self.file_btn)
        lay.addWidget(self.start_box)

    def _shape_part(self, lay: QVBoxLayout) -> None:
        from .land_draw import HANDS

        self.shape_box = QWidget()
        v = QVBoxLayout(self.shape_box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(4)
        self.hand_btns: dict[str, QToolButton] = {}
        for title, names in (("Sculpt", ("raise", "lower", "smooth", "flatten")), ("Draw", ("river", "range", "valley", "coast")),
                             ("Paint Surface", ("grass", "dirt", "sand", "scree", "rock", "snow"))):  # fmt: skip
            box = PropPanel(title)
            v.addWidget(box)
            g = QGridLayout()
            g.setSpacing(4)
            wide = 4 if len(names) == 4 else 3
            for i, k in enumerate(names):
                b = QToolButton()
                b.setText(HANDS[k][0])
                b.setToolTip(HANDS[k][1])
                b.setCheckable(True)
                b.setObjectName("toggle")
                b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
                b.clicked.connect(lambda _=False, k=k: self.take(k))
                g.addWidget(b, i // wide, i % wide)
                self.hand_btns[k] = b
            box.body_layout.addLayout(g)
        self.brush_box = QWidget()
        n = QGridLayout(self.brush_box)
        n.setContentsMargins(0, 2, 0, 0)
        n.setHorizontalSpacing(4)
        n.setVerticalSpacing(0)
        self.brush: dict[str, QDoubleSpinBox] = {}
        self.brush_words: dict[str, QLabel] = {}
        for i, (key, word, tip, hi, step, dec) in enumerate((("size", "Size", "Radius of the brush, or how wide a line is", 1e5, 5.0, 1), ("strength", "Strength", "How much one stroke does", 1e4, 0.1, 2),
                                              ("soft", "Falloff", "0 a hard edge, 1 fades from the middle", 1.0, 0.05, 2))):  # fmt: skip
            s = RealSpinBox()
            s.setRange(0.01 if key == "size" else 0.0, hi)
            s.setSingleStep(step)
            s.setDecimals(dec)
            s.setToolTip(tip)
            s.setAccessibleName(word)
            s.setKeyboardTracking(False)
            s.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
            s.valueChanged.connect(self._brush_set)
            s.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            self.brush_words[key] = QLabel(word)
            n.addWidget(self.brush_words[key], 0, i)
            n.addWidget(s, 1, i)
            n.setColumnStretch(i, 1)
            self.brush[key] = s
        self.erase_box = QCheckBox("Erase")
        self.erase_box.setToolTip("Take painted ground away again")
        self.erase_box.toggled.connect(self._erase)
        n.addWidget(self.erase_box, 1, 3)
        brush = PropPanel("Brush")
        v.addWidget(brush)
        v = brush.body_layout
        v.addWidget(self.brush_box)
        self.shape_hint = QLabel()
        self.shape_hint.setObjectName("faint")
        self.shape_hint.setWordWrap(True)
        v.addWidget(self.shape_hint)
        lay.addWidget(self.shape_box)

    def _settings_part(self, lay: QVBoxLayout) -> None:
        self.settings_box = QWidget()
        v = QVBoxLayout(self.settings_box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(4)
        top = QHBoxLayout()
        self.add_btn = QPushButton("Add Terrain Layer")
        self.add_btn.setToolTip("Put another part on the land: the sea, water, erosion after what you shaped, rock layers …")
        self.add_menu = QMenu(self.add_btn)
        for what, word in (("sea", "Sea"), ("water", "Water Surface"), ("rivers", "River Banks"), ("erosion", "Erosion"),
                           ("ravines", "Ravines"), ("rock layers", "Strata"), ("cliffs", "Cliffs"), ("pattern", "Noise Pattern"),
                           ("snow line", "Snow Line"), ("colours", "Color Palette")):  # fmt: skip
            self.add_menu.addAction(word, lambda what=what: self.edit("terrain_add", what=what))
        assert len(self.add_menu.actions()) == len(ADDS)
        self.add_btn.setMenu(self.add_menu)
        top.addWidget(self.add_btn)
        v.addLayout(top)
        self.groups = QVBoxLayout()
        self.groups.setSpacing(8)
        v.addLayout(self.groups)
        self.rows: dict[tuple[str, str], Any] = {}
        self._have: list | None = None
        lay.addWidget(self.settings_box)

    def _detail_part(self, lay: QVBoxLayout) -> None:
        self.detail_part = QWidget()
        v = QVBoxLayout(self.detail_part)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)
        build = PropPanel("Resolution")
        v.addWidget(build)
        v = build.body_layout
        form = QFormLayout()
        form.setSpacing(8)
        self.tile_box = QComboBox()
        self.tile_box.addItem("Whole Terrain", 0.0)
        for s in TILE_SIZES:
            self.tile_box.addItem(_metres(s), s)
        self.tile_box.setToolTip("How much of the land to build round its middle")
        self.detail_box = QComboBox()
        self.detail_box.addItem("Automatic", 0.0)
        for s in NEAR_DETAIL:
            self.detail_box.addItem(f"{s:g} m", s)
        self.detail_box.setToolTip("Size of the smallest shape away from the fine ground: finer shows more ravines and rocks and takes longer")
        self.fine_box = QComboBox()
        for s, label in FINE:
            self.fine_box.addItem(label, s)
        self.fine_box.setToolTip("Stones and soil built as real geometry down to this size, in the middle of the tile or under the camera; coarser in rings farther out")
        self.follow_box = QCheckBox("Follow Camera")
        self.follow_box.setToolTip("Keep the finest ground under the shot's camera, along its whole move (adds a Follow Camera node)")
        self.fly_box = QCheckBox("Follow Viewport")
        self.fly_box.setToolTip("Fine ground where you look from in this window too: it is built once you stop moving, which takes a while on a large tile")
        self.fine_box.currentIndexChanged.connect(lambda _i: self.refresh())
        form.addRow("Built Area", self.tile_box)
        form.addRow("Background Resolution", self.detail_box)
        form.addRow("Smallest Detail", self.fine_box)
        form.addRow("", self.follow_box)
        form.addRow("", self.fly_box)
        v.addLayout(form)
        row = QHBoxLayout()
        self.build_btn = QPushButton("Build")
        self.build_btn.setObjectName("primary")
        self.build_btn.setToolTip("Build the land this finely")
        self.build_btn.clicked.connect(self.build)
        self.export_btn = QPushButton("Export…")
        self.export_btn.setToolTip("Write the tile as EXR heights and OBJ / USD meshes with splat weights; neighbouring tiles share their edges exactly")
        self.export_btn.clicked.connect(self._ask_export)
        row.addWidget(self.build_btn, 1)
        row.addWidget(self.export_btn)
        v.addLayout(row)
        self.maps = None
        if self.pen is not None:
            from .land_draw import YourMaps

            self.maps = YourMaps(self.pen, self.edit)
            cast(QVBoxLayout, self.detail_part.layout()).addWidget(self.maps)
        lay.addWidget(self.detail_part)

    # -- state -----------------------------------------------------------------------------------------------
    def land_width(self) -> float:
        t = self.watch.terrain
        if t is None:
            return 1000.0
        x0, _y0, x1, _y1 = t.extent()
        return x1 - x0

    def tile(self) -> float:
        return float(self.tile_box.currentData()) or float(math.ceil(self.land_width()))

    def detail(self) -> float:
        return float(self.detail_box.currentData()) or max(round(self.tile() / 1024.0, 2), 0.05)

    def fine(self) -> float:
        return float(self.fine_box.currentData())

    def refresh(self) -> None:
        pv = self.watch.current()
        t = self.watch.terrain
        has = t is not None
        self.follow_box.setEnabled(has and self.fine() > 0)
        self.fly_box.setEnabled(has and self.fine() > 0)
        for w in (self.shape_box, self.settings_box, self.detail_part, self.other_btn):
            w.setVisible(has)
        for w in (self.build_btn, self.export_btn, self.tile_box, self.detail_box, self.fine_box):
            w.setEnabled(has)
        self.start_box.setVisible(not has or self.other_btn.isChecked())
        self._sync_settings()
        if not has:
            self.status.setText(f"The terrain can't be made: {self.watch.error}" if self.watch.error else "No terrain. Choose a preset")
            return
        text = f"{_metres(round(self.land_width()))} across"
        if pv is None or pv.rough:
            text += " · quick look, getting sharper"  # (one line: heights come with the sharp land)
        else:
            text += f" · {pv.hrange[0]:.0f} to {pv.hrange[1]:.0f} m high"
        self.status.setText(text)

    def working(self, done: int, total: int, message: str) -> None:
        """The land is being worked out: how far."""
        self.bar.setRange(0, max(total, 0))
        self.bar.setValue(done)
        self.bar.setToolTip(message)
        self.bar.show()
        self.cancel_btn.show()

    def rested(self) -> None:
        self.bar.hide()
        self.cancel_btn.hide()

    def _chain(self) -> list[tuple[str, dict]]:
        from ..core import nodegraph as G
        from ..core.terrain_commands import chain

        g = self.watch.graph_of() or {}
        return [(k, g["nodes"][k]) for k in chain(G.Graph(g))] if g.get("nodes") else []

    def _sync_settings(self) -> None:
        from ..core import nodegraph as G

        have = self._chain()
        shape = [(k, n["type"]) for k, n in have]
        if shape != self._have:
            self._have = shape
            self.rows = {}
            while self.groups.count():
                it = self.groups.takeAt(0)
                w = it.widget() if it is not None else None
                if w is not None:
                    w.hide()
                    w.deleteLater()
            for k, n in have:
                if n["type"] in COMMON:
                    self.groups.addWidget(self._group(k, n, G.type_for(n)))
        for (k, p), w in self.rows.items():
            n = next(n for q, n in have if q == k)
            v = n["params"].get(p, G.type_for(n).defaults[p])
            if isinstance(w, Row):
                w.show(float(v))
            elif isinstance(w, ChoiceBox):
                with QSignalBlocker(w):
                    w.put(v)
            else:
                with QSignalBlocker(w):
                    w.setChecked(bool(v))

    def _group(self, node: str, n: dict, kind) -> QWidget:
        title, names = COMMON[n["type"]]
        w = PropPanel(title)
        g = QGridLayout()
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(4)
        g.setColumnStretch(1, 1)
        more = QToolButton()
        more.setText("All…")
        more.setAutoRaise(True)
        more.setToolTip(f"Every setting of {kind.label}, in Properties")
        more.clicked.connect(lambda: self.inspect(node))
        away = QToolButton()
        away.setText("✕")
        away.setAutoRaise(True)
        away.setToolTip(f"Take {title.lower()} away")
        away.setVisible(n["type"] not in ("terrain_macro", "terrain_preset", "terrain_place"))
        away.clicked.connect(lambda: self.edit("terrain_remove", node=node))
        w.add_to_header(more)
        w.add_to_header(away)
        for i, p in enumerate(names, 1):
            spec = kind.params[p]
            v = n["params"].get(p, kind.defaults[p])
            if spec.choices:
                c = ChoiceBox(spec.choices, v, spec.help, spec.label)
                c.activated.connect(lambda _i, c=c, p=p: self.set_param(node, p, c.key()))
                g.addWidget(QLabel(spec.label), i, 0)
                g.addWidget(c, i, 1, 1, 2)
                self.rows[node, p] = c
            elif spec.toggle:
                b = QCheckBox(spec.label)
                b.setChecked(bool(v))
                b.setToolTip(spec.help)
                b.toggled.connect(lambda on, p=p: self.set_param(node, p, bool(on)))
                g.addWidget(b, i, 0, 1, 3)
                self.rows[node, p] = b
            else:
                self.rows[node, p] = Row(self, node, p, spec, float(v), g, i)
        w.body_layout.addLayout(g)
        return w

    def _sync_shape(self) -> None:
        from .land_draw import FIRST, HANDS, IN_METRES, LAND, LINES

        pen = self.pen
        on = pen is not None and pen.target == LAND
        for k, b in self.hand_btns.items():
            b.setChecked(on and pen.hand == k)
        self.brush_box.setVisible(on)
        if not on:
            moving = pen is not None and pen.kind() == "spline"
            self.shape_hint.setText("Drag its points to move them; click one and press X to take it away." if moving else "Pick a tool, then work on the land in the picture or on the map.")
            return
        for w in (self.brush["strength"], self.brush_words["strength"]):
            w.setVisible(pen.hand not in ("river", "coast"))
        self.erase_box.setVisible(pen.hand not in FIRST)
        self.shape_hint.setText(HANDS[pen.hand][1] + (". Click point after point; double-click or Enter ends the line" if pen.hand in LINES else ". Drag over the land; [ and ] change the size") + ". Esc puts it away.")
        with QSignalBlocker(self.erase_box):
            self.erase_box.setChecked(pen.erase)
        for s, v in zip(self.brush.values(), pen.numbers(), strict=True):
            if not s.hasFocus() or not s.lineEdit().isModified():
                with QSignalBlocker(s):
                    s.setValue(v)
        self.brush["size"].setSuffix(" m")
        self.brush["strength"].setSuffix(" m" if pen.hand in IN_METRES else "")

    def showEvent(self, e):
        super().showEvent(e)
        self.refresh()
        self._sync_shape()
        self.timer.start()

    def hideEvent(self, e):
        self.timer.stop()
        super().hideEvent(e)

    # -- actions ---------------------------------------------------------------------------------------------
    def set_param(self, node: str, param: str, value) -> None:
        self.edit("set_node_param", name=node, param=param, value=value)

    def take(self, hand: str) -> None:
        """Take up a brush or a line for the land, or put it down when it is in hand."""
        from .land_draw import LAND

        if self.pen is None:
            return
        if self.pen.target == LAND and self.pen.hand == hand:
            self.pen.set_target(None)
        else:
            self.pen.take(hand)
            self.begin()
        self._sync_shape()

    def _brush_set(self) -> None:
        if self.pen is not None:
            self.pen.set_numbers(*(s.value() for s in self.brush.values()))

    def _erase(self, on: bool) -> None:
        if self.pen is not None:
            self.pen.erase = bool(on)
            self.pen.changed.emit()

    def _begin_land(self, **args) -> None:
        self.other_btn.setChecked(False)
        self.edit("terrain_start", **args)

    def start_preset(self, name: str) -> None:
        self._begin_land(preset=name)

    def start_place(self, at: str = "") -> None:
        i = self.place_box.findText(self.place_box.currentText())
        at = at or (str(self.place_box.itemData(i)) if i >= 0 else self.place_box.currentText()).strip()
        if at:
            self._begin_land(place=at, wide=1000.0 * self.wide_box.value())

    def start_survey(self, path: str) -> None:
        if path:
            self._begin_land(path=path, wide=1000.0 * self.wide_box.value())

    def _ask_survey(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open a survey of heights", "", "GeoTIFF heights (*.tif *.tiff)")
        self.start_survey(path)

    def build(self) -> None:
        if self.watch.terrain is None:
            return
        self.edit("terrain_build", size=self.tile(), cell=self.detail(), fine=self.fine(),
                  follow_camera=self.fine() > 0 and self.follow_box.isChecked(),
                  follow_view=self.fine() > 0 and self.fly_box.isChecked())  # fmt: skip

    def export_to(self, out_dir: str) -> None:
        if self.watch.terrain is None or not out_dir:
            return
        self.send("terrain_export", out_dir=out_dir, size=self.tile(), step=self.detail(), formats=list(EXPORT_FORMATS))

    def _ask_export(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Export terrain tiles to")
        if d:
            self.export_to(d)
