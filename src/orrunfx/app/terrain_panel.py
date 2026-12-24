# SPDX-License-Identifier: GPL-3.0-or-later
"""The Terrain board's Build panel (bible v3 section 7, docs/TERRAIN.md "Terrain board").

Beside the Lens in the Terrain bench. It names the terrain the board shows (the same one the map card draws),
starts one from a preset when the scene has none, and bakes a tile of it into a field model (Tile size, Near
detail, Fine ground, Follow camera, Build) or exports tiles (EXR heights, OBJ and USD meshes with splat weights). Every action is a command
sent to the worker, so a big build never holds the window.
"""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
                               QWidget)

from ..core.terrain_commands import NEAR_DETAIL, TILE_SIZES
from ..terrain import presets as TP

DEFAULT_TILE = 512.0  # the mockup's Tile size
DEFAULT_DETAIL = 2.0  # metres per brick cell near the camera: a 512 m tile builds in a few seconds on a laptop
FINE = [(0.0, "Off"), (0.1, "10 cm"), (0.05, "5 cm"), (0.02, "2 cm"), (0.01, "1 cm")]  # finest cell of the ground round the spot
DEFAULT_FINE = 0.05
EXPORT_FORMATS = ["exr", "obj", "usd"]


def _metres(v: float) -> str:
    return f"{v / 1000:g} km" if v >= 1000 else f"{v:g} m"


class TerrainBuildPanel(QWidget):
    """``edit(command, **args)`` queues a scene edit (the window's graph edit: it stops playback and recooks),
    ``send(command, **args)`` any other command; ``watch`` is the window's TerrainWatch (what the map shows)."""

    def __init__(self, edit: Callable[..., None], send: Callable[..., None], watch, parent=None, pen=None):
        super().__init__(parent)
        self.setObjectName("terrainBuild")
        self.edit = edit
        self.send = send
        self.watch = watch
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(8)
        self.status = QLabel()
        self.status.setObjectName("terrainStatus")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        start = QHBoxLayout()
        self.preset_box = QComboBox()
        for name in TP.names():
            self.preset_box.addItem(TP.PRESETS[name]["label"], name)
            self.preset_box.setItemData(self.preset_box.count() - 1, TP.PRESETS[name]["help"], 3)  # tooltip role
        self.preset_btn = QPushButton("Start from preset")
        self.preset_btn.setToolTip("Add a Terrain Preset node to the Graph: a finished landscape to start from")
        self.preset_btn.clicked.connect(self.start_preset)
        start.addWidget(self.preset_box, 1)
        start.addWidget(self.preset_btn)
        lay.addLayout(start)
        form = QFormLayout()
        form.setSpacing(8)
        self.tile_box = QComboBox()
        for v in TILE_SIZES:
            self.tile_box.addItem(_metres(v), v)
        self.tile_box.setCurrentIndex(TILE_SIZES.index(DEFAULT_TILE))
        self.tile_box.setToolTip("How much terrain to build round the origin, metres a side")
        self.detail_box = QComboBox()
        for v in NEAR_DETAIL:
            self.detail_box.addItem(f"{v:g} m", v)
        self.detail_box.setCurrentIndex(NEAR_DETAIL.index(DEFAULT_DETAIL))
        self.detail_box.setToolTip("The brick cell away from the fine ground: finer shows more ravines and rocks "
                                   "and takes longer")
        form.addRow("Tile size", self.tile_box)
        self.fine_box = QComboBox()
        for v, label in FINE:
            self.fine_box.addItem(label, v)
        self.fine_box.setCurrentIndex([v for v, _ in FINE].index(DEFAULT_FINE))
        self.fine_box.setToolTip("Stones and soil built as real geometry down to this size, in the middle of the tile or "
                                 "under the camera; coarser in rings farther out")
        self.follow_box = QCheckBox("Follow camera")
        self.follow_box.setToolTip("Keep the finest ground under the shot's camera, along its whole move "
                                   "(adds a Follow Camera node)")
        self.fly_box = QCheckBox("Also where you fly")
        self.fly_box.setToolTip("Fine ground where you look from in this window too: it is built once you stop moving, which "
                                "takes a while on a large tile")
        self.fine_box.currentIndexChanged.connect(lambda _i: self.refresh())
        form.addRow("Far detail", self.detail_box)
        form.addRow("Fine ground", self.fine_box)
        form.addRow("", self.follow_box)
        form.addRow("", self.fly_box)
        lay.addLayout(form)
        row = QHBoxLayout()
        self.build_btn = QPushButton("Build")
        self.build_btn.setObjectName("primary")
        self.build_btn.setToolTip("Bake the tile into a field model the viewport and renderer draw directly")
        self.build_btn.clicked.connect(self.build)
        self.export_btn = QPushButton("Export…")
        self.export_btn.setToolTip("Write the tile as EXR heights and OBJ / USD meshes with splat weights; "
                                   "neighbouring tiles share their edges exactly")
        self.export_btn.clicked.connect(self._ask_export)
        row.addWidget(self.build_btn, 1)
        row.addWidget(self.export_btn)
        lay.addLayout(row)
        self.maps = None
        if pen is not None:
            from .land_draw import YourMaps

            self.maps = YourMaps(pen, edit)
            lay.addWidget(self.maps)
        lay.addStretch(1)
        self.timer = QTimer(self)
        self.timer.setInterval(500)
        self.timer.timeout.connect(self.refresh)
        self.refresh()

    # -- state -----------------------------------------------------------------------------------------------
    def tile(self) -> float:
        return float(self.tile_box.currentData())

    def detail(self) -> float:
        return float(self.detail_box.currentData())

    def fine(self) -> float:
        return float(self.fine_box.currentData())

    def refresh(self) -> None:
        pv = self.watch.current()
        t = self.watch.terrain
        has = t is not None
        for w in (self.build_btn, self.export_btn, self.tile_box, self.detail_box, self.fine_box):
            w.setEnabled(has)
        self.follow_box.setEnabled(has and self.fine() > 0)
        self.fly_box.setEnabled(has and self.fine() > 0)
        if not has:
            why = f" ({self.watch.error})" if self.watch.error else ""
            self.status.setText("No terrain yet: start from a preset, or add a Terrain Macro node in the Graph" + why)
            return
        x0, _y0, x1, _y1 = t.extent()
        text = f"{_metres(x1 - x0)} world · {len(t.stages)} stages"
        if pv is not None:
            text += f" · height {pv.hrange[0]:.0f} to {pv.hrange[1]:.0f} m"
        elif self.watch.busy():
            text += " · solving…"
        self.status.setText(text)

    def showEvent(self, e):
        super().showEvent(e)
        self.refresh()
        self.timer.start()

    def hideEvent(self, e):
        self.timer.stop()
        super().hideEvent(e)

    # -- actions ---------------------------------------------------------------------------------------------
    def start_preset(self) -> None:
        self.edit("create_node", type="terrain_preset",
                  params={"preset": self.preset_box.currentData()})

    def build(self) -> None:
        if self.watch.terrain is None:
            return
        self.edit("terrain_build", size=self.tile(), cell=self.detail(), fine=self.fine(),
                  follow_camera=self.fine() > 0 and self.follow_box.isChecked(),
                  follow_view=self.fine() > 0 and self.fly_box.isChecked())

    def export_to(self, out_dir: str) -> None:
        if self.watch.terrain is None or not out_dir:
            return
        self.send("terrain_export", out_dir=out_dir, size=self.tile(), step=self.detail(),
                  formats=list(EXPORT_FORMATS))

    def _ask_export(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Export terrain tiles to")
        if d:
            self.export_to(d)
