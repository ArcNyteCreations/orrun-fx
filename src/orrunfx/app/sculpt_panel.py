# SPDX-License-Identifier: GPL-3.0-or-later
"""Sculpt mode's box (M3): brushes, radius and strength, falloff, stamp and mirror, the tissue the strokes land on,
the layer stack (each layer's tissue, strokes and corrective keys, the active layer's opacity) and, on a Character
Body, the corrective's driver joint and its bend.

The same look and rules as the Edit mode box: words, never colour alone; the tissue chips say their tissue; the
layer rows say their tissue and keys. Every control sends a command, so an agent sees and undoes the same changes.
"""

from __future__ import annotations

import json

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QGridLayout, QMenu, QVBoxLayout, QWidget

from ..core.params import ParamSpec
from ..sculpt.brushes import BRUSH_WORDS, BRUSHES, FALLOFFS, GROUPS, STAMPS
from .stage.components import PanelFrame, StageButton
from .stage.editbox import BOX_W, ScrubField
from .theme import TOKENS
from .tool_rows import Choice, axes, box, rows_in, side_by_side

TISSUES = ("bone", "muscle", "fat", "skin", "detail")
TISSUE_TIPS = {"bone": "Bone: the bone under everything; the body regrows over it (1)",
               "muscle": "Muscle: the muscle's shape; the bulge moves and flexes with it (2)",
               "fat": "Fat: fat thickness under the skin (3)",
               "skin": "Skin: the skin surface, riding the bones (4)",
               "detail": "Detail: fine marks on a fine grid (5)"}  # fmt: skip
RADIUS = ParamSpec("Radius", "px", 4, 600, 10, 200, 1, 0)
STRENGTH = ParamSpec("Strength", "", 0, 1, 0, 1, 0.01, 2)
OPACITY = ParamSpec("Opacity", "", -2, 2, 0, 1, 0.01, 2)
BEND = ParamSpec("Bend", "°", -180, 180, 0, 160, 1, 0)
STABILIZE = ParamSpec("Stabilize", "", 0, 4, 0, 2, 0.05, 2)
JITTER = ParamSpec("Jitter", "", 0, 2, 0, 1, 0.05, 2)
RADIAL = ParamSpec("Radial", "", 1, 64, 1, 16, 1, 0)
TILES = ParamSpec("Tiles", "", 1, 16, 1, 8, 1, 0)
MASK_WORDS = {"grow": "Grow Mask", "shrink": "Shrink Mask", "smooth": "Smooth Mask", "sharpen": "Sharpen Mask",
              "contrast": "Increase Contrast", "invert": "Invert Mask", "clear": "Clear Mask"}  # fmt: skip


class SculptPanel(PanelFrame):
    """The Sculpt mode box. ``sync()`` re-reads the mode and places the box."""

    def __init__(self, viewport: QWidget, mode, stage=None):
        super().__init__(viewport)
        self.setObjectName("stageSculptBox")
        self.setFixedWidth(BOX_W + 130)
        self.viewport = viewport
        self.mode = mode
        self.stage = stage
        lay = QVBoxLayout(self)
        rim = int(TOKENS["space.2"])
        lay.setContentsMargins(rim + 4, rim, rim + 4, rim)
        lay.setSpacing(int(TOKENS["space.1"]))
        # brushes: one group's grid at a time, the group tabs above it
        brush = box("Brush", "sculptBrush", self)
        lay.addWidget(brush)
        self.group_buttons: dict[str, StageButton] = {}
        for g, members in GROUPS:
            btn = StageButton(g, f"{g} brushes: {', '.join(BRUSH_WORDS[b] for b in members)}", checkable=True)
            btn.setObjectName(f"sculptGroup_{g}")
            btn.clicked.connect(lambda _=False, k=g: self._group(k))
            self.group_buttons[g] = btn
        brush.body_layout.addWidget(side_by_side(*self.group_buttons.values()))
        self.group = GROUPS[0][0]
        grid = QGridLayout()
        grid.setSpacing(2)
        self.brush_buttons: dict[str, StageButton] = {}
        for _g, members in GROUPS:
            for i, b in enumerate(members):
                btn = StageButton(BRUSH_WORDS[b], f"{BRUSH_WORDS[b]} brush", checkable=True)
                btn.setObjectName(f"sculptBrush_{b}")
                btn.clicked.connect(lambda _=False, k=b: self._brush(k))
                grid.addWidget(btn, i // 3, i % 3)  # groups share the cells: only the shown group's are visible
                self.brush_buttons[b] = btn
        for b in BRUSHES:  # a brush in no group (none today) still gets a button, in the last group's grid
            if b not in self.brush_buttons:
                btn = StageButton(BRUSH_WORDS[b], f"{BRUSH_WORDS[b]} brush", checkable=True)
                btn.setObjectName(f"sculptBrush_{b}")
                btn.clicked.connect(lambda _=False, k=b: self._brush(k))
                grid.addWidget(btn, 4, len(self.brush_buttons) % 3)
                self.brush_buttons[b] = btn
        brush.body_layout.addLayout(grid)
        # the Project brush's targets, shown with that brush only
        self.onto_btn = StageButton("", "Project Onto: the other fields this brush moves the surface onto "
                                    "(Ctrl while painting only pushes outward)")  # fmt: skip
        self.onto_btn.setObjectName("sculptProjectOnto")
        self.onto_menu = QMenu(self)
        self.onto_menu.aboutToShow.connect(self._fill_onto)
        self.onto_btn.setMenu(self.onto_menu)
        brush.body_layout.addWidget(self.onto_btn)

        rows = rows_in(settings := box("Brush Settings", "sculptBrushSettings", self))
        lay.addWidget(settings)
        self.radius = ScrubField(RADIUS, mode.radius_px, "Brush radius")
        self.radius.committed.connect(self._radius)
        rows.add("Radius", self.radius, "The brush's radius in the view  (F)")
        self.strength = ScrubField(STRENGTH, mode.strength, "Brush strength")
        self.strength.committed.connect(self._strength)
        rows.add("Strength", self.strength, "How much a stroke does  (Shift+F)")
        self.falloff = Choice("Falloff", ((k, k.replace("_", " ").title()) for k in FALLOFFS if k != "curve"), lambda k: self._set("falloff", k),
                              "How the brush fades to its rim")
        self.falloff.setObjectName("sculptFalloff")
        rows.add("Falloff", self.falloff)
        self.stamp = Choice("Texture", ((k, k.replace("_", " ").title()) for k in STAMPS), lambda k: self._set("stamp", k), "A pattern the brush lays down")
        self.stamp.setObjectName("sculptStamp")
        rows.add("Texture", self.stamp)

        rows = rows_in(stroke := box("Stroke", "sculptStroke", self))
        lay.addWidget(stroke)
        self.stabilize = ScrubField(STABILIZE, mode.stabilize, "Stabilize Stroke: the brush follows the pointer on a loose rope this many brush radii long")
        self.stabilize.committed.connect(lambda v: self._set("stabilize", float(v)))
        rows.add("Stabilize Stroke", self.stabilize)
        self.jitter = ScrubField(JITTER, mode.jitter, "Jitter: the brush strays to the sides of the stroke by up to this many brush radii")
        self.jitter.committed.connect(lambda v: self._set("jitter", float(v)))
        rows.add("Jitter", self.jitter)

        rows = rows_in(sym := box("Symmetry", "sculptSymmetry", self))
        lay.addWidget(sym)
        mirror, self.sym_buttons = axes("sculptMirror", "Mirror strokes across the {} plane", mode.toggle_symmetry)
        rows.add("Mirror", mirror, "Mirror strokes across these planes")
        self.radial = ScrubField(RADIAL, mode.radial, "Radial symmetry: copies of each stroke turned round the axis "
                                 "through the middle (1: off)")  # fmt: skip
        self.radial.setObjectName("sculptRadial")
        self.radial.committed.connect(lambda v: mode.set_radial(int(round(v))))
        rows.add("Radial", self.radial)
        self.radial_axis = Choice("Radial Axis", (("x", "X"), ("y", "Y"), ("z", "Z")), lambda k: mode.set_radial(mode.radial, k),
                                  "The axis the radial copies turn round")
        self.radial_axis.setObjectName("sculptRadialAxis")
        rows.add("Radial Axis", self.radial_axis)
        self.tiles = ScrubField(TILES, mode.tile_count, "Tiling symmetry: copies of each stroke along X (1: off)")
        self.tiles.committed.connect(self._tiles)
        rows.add("Tiling", self.tiles)

        masks = box("Mask", "sculptMask", self)
        lay.addWidget(masks)
        self.mask_btn = StageButton("Mask", "Mask filters and masks from cavity, slope or the view")
        self.mask_btn.setObjectName("sculptMaskMenu")
        self.mask_btn.setMenu(self.mask_menu())
        self.gesture_btn = StageButton("Gesture", "Box and lasso: mask, hide, trim or line project by drawing on "
                                       "the view")  # fmt: skip
        self.gesture_btn.setObjectName("sculptGestureMenu")
        self.gesture_btn.setMenu(self.gesture_menu())
        self.extract_btn = StageButton("Extract", "Make a shell part from the masked area (or slice it out)")
        self.extract_btn.setObjectName("sculptExtractMenu")
        em = QMenu(self)
        em.addAction("Extract Mask", lambda: mode.extract("extract"))
        em.addAction("Slice to New Object", lambda: mode.extract("slice_out"))
        em.addAction("Slice and Remove", lambda: mode.extract("slice"))
        self.extract_btn.setMenu(em)
        masks.body_layout.addWidget(side_by_side(self.mask_btn, self.gesture_btn, self.extract_btn))

        # tissues (bodies)
        self.tissue_box = box("Tissue", "sculptTissue", self)
        self.tissue_box.toggle.setToolTip("What new strokes shape; a layer keeps its tissue  (1 to 5)")
        lay.addWidget(self.tissue_box)
        self.tissue_buttons: dict[str, StageButton] = {}
        for t in TISSUES:
            b = StageButton(t.capitalize(), TISSUE_TIPS[t], checkable=True)
            b.setObjectName(f"sculptTissue_{t}")
            b.clicked.connect(lambda _=False, k=t: mode.set_tissue(k))
            self.tissue_buttons[t] = b
        self.tissue_box.body_layout.addWidget(side_by_side(*self.tissue_buttons.values()))

        layers = box("Layers", "sculptLayers", self)
        lay.addWidget(layers)
        self.rows = QWidget(self)
        self.rows_lay = QVBoxLayout(self.rows)
        self.rows_lay.setContentsMargins(0, 0, 0, 0)
        self.rows_lay.setSpacing(2)
        layers.body_layout.addWidget(self.rows)
        self.new_layer_btn = StageButton("New Layer", "The next stroke starts a new layer  (N)")
        self.new_layer_btn.setObjectName("sculptNewLayer")
        self.new_layer_btn.clicked.connect(mode.new_layer)
        self.health_btn = StageButton("", "Whether the distances round this layer's strokes are still true ones, which trims, bevels and "
                                      "collisions rely on")  # fmt: skip
        self.health_btn.setObjectName("sculptHealth")
        self.health_btn.clicked.connect(mode.check_health)
        layers.body_layout.addWidget(side_by_side(self.new_layer_btn, self.health_btn))
        rows = rows_in(layers)
        self.opacity = ScrubField(OPACITY, 1.0, "Layer opacity")
        self.opacity.committed.connect(self._opacity)
        rows.add("Opacity", self.opacity)

        # corrective: a layer blended in by how far a joint is bent
        self.corr = box("Corrective Shape", "sculptCorrective", self)
        lay.addWidget(self.corr)
        rows = rows_in(self.corr)
        self.driver = Choice("Driver", (), self._drive, "The joint whose angle blends this layer in; strokes made with the joint bent are keyed at that angle")
        self.driver.setObjectName("sculptDriver")
        rows.add("Driver", self.driver)
        self.bend = ScrubField(BEND, 0.0, "Driver joint bend")
        self.bend.committed.connect(self._bend)
        rows.add("Bend", self.bend)
        lay.addStretch(1)
        self.hide()

    # -- reading -------------------------------------------------------------------------------------------
    def sync(self) -> None:
        m = self.mode
        if not m.active:
            self.hide()
            return
        shown = next((g for g, members in GROUPS if m.brush in members), self.group)
        self.group = shown
        members = dict(GROUPS).get(shown, ())
        for g, btn in self.group_buttons.items():
            btn.setChecked(g == shown)
        for b, btn in self.brush_buttons.items():
            btn.setChecked(b == m.brush and m.tool is None)
            btn.setVisible(b in members or not any(b in ms for _g, ms in GROUPS))
        self.gesture_btn.setText(f"Gesture: {m.gesture_word()}" if m.tool else "Gesture")
        self.stabilize.set_value(m.stabilize)
        self.jitter.set_value(m.jitter)
        self.tiles.set_value(m.tile_count)
        self.radial.set_value(m.radial)
        self.radial_axis.put(m.radial_axis)
        onto = m.targets()
        self.onto_btn.setVisible(m.brush == "project" and m.tool is None)
        self.onto_btn.setText(f"Project Onto: {', '.join(onto) or 'pick a field'}")
        self.health_btn.setText(m.health_word())
        self.health_btn.setEnabled(m.layer is not None)
        self.radius.set_value(m.radius_px)
        self.strength.set_value(m.strength)
        self.falloff.put(m.falloff)
        self.stamp.put(m.stamp)
        for a, b in self.sym_buttons.items():
            b.setChecked(a in m.symmetry)
        body = bool(m.info.get("body"))
        self.tissue_box.setVisible(body)
        for t, b in self.tissue_buttons.items():
            b.setChecked(t == m.tissue)
        self._fill_rows()
        row = m.active_row()
        self.opacity.setEnabled(row is not None)
        if row is not None:
            self.opacity.set_value(float(row["opacity"]))
        self.corr.setVisible(body)
        if body:
            drv = (row.get("driver") or "") if row is not None else m.driver
            self.driver.clear()
            for j in ["", *(j for j in (m.info.get("joints") or []) if j != "root")]:
                self.driver.addItem(j or "None", j)
            self.driver.put(drv)
            self.bend.setEnabled(bool(drv))
            self.bend.set_value(float((m.info.get("angles") or {}).get(drv, 0.0)) if drv else 0.0)
        self.show()
        self._fit()
        QTimer.singleShot(0, self, self._fit)

    def _fill_rows(self) -> None:
        while self.rows_lay.count():
            it = self.rows_lay.takeAt(0)
            w = it.widget() if it is not None else None
            if w is not None:
                w.deleteLater()
        for r in self.mode.layers:
            keys = f" · keys {', '.join(f'{k:g}°' for k in r['keys'])}" if r["keys"] else ""
            text = f"{r['name']} · {r['tissue']} · {r['strokes']} strokes{keys}"
            b = StageButton(text, "Make this the active layer: strokes go into it", checkable=True)
            b.setObjectName("sculptLayerRow")
            b.setChecked(r["name"] == self.mode.layer)
            b.clicked.connect(lambda _=False, n=r["name"]: self._pick(n))
            self.rows_lay.addWidget(b)

    def _fit(self) -> None:
        if not self.isVisible():
            return
        lay = self.layout()
        h = lay.totalHeightForWidth(self.width()) if lay is not None else 0
        if h > 0 and h != self.height():
            self.setFixedHeight(h)

    # -- acting --------------------------------------------------------------------------------------------
    def mask_menu(self) -> QMenu:
        m = QMenu(self)
        for k, word in MASK_WORDS.items():
            m.addAction(word, lambda k=k: self.mode.mask_filter(k))
        m.addSeparator()
        m.addAction("Mask from Cavity", lambda: self.mode.mask_from("cavity"))
        m.addAction("Mask by View Normal", lambda: self.mode.mask_from("slope"))
        m.addSeparator()
        m.addAction("Reveal All Face Sets", self.mode.show_all)
        return m

    def gesture_menu(self) -> QMenu:
        from .sculpt_mode import GESTURES

        m = QMenu(self)
        m.addAction("Brush, No Gesture", lambda: self.mode.set_tool(None))
        m.addSeparator()
        for k, (_shape, word) in GESTURES.items():
            m.addAction(word, lambda k=k: self.mode.set_tool(k))
        return m

    def _fill_onto(self) -> None:
        """The other fields in the scene, the picked ones ticked."""
        self.onto_menu.clear()
        names = self.mode.onto_choices()
        for n in names:
            a = self.onto_menu.addAction(n, lambda n=n: self.mode.set_onto(n))
            a.setCheckable(True)
            a.setChecked(n in self.mode.targets())
        if not names:
            self.onto_menu.addAction("No Other Field in the Scene").setEnabled(False)

    def _group(self, g: str) -> None:
        self.group = g
        members = dict(GROUPS)[g]
        if self.mode.brush not in members:
            self.mode.set_brush(members[0])  # a tab shows its group and picks its first brush
        else:
            self.sync()

    def _brush(self, b: str) -> None:
        if self.mode.tool is not None:
            self.mode.set_tool(None)
        self.mode.set_brush(b)

    def _set(self, what: str, v: float | str) -> None:
        setattr(self.mode, what, v)
        self.mode.refresh()

    def _tiles(self, v: float) -> None:
        m = self.mode
        m.tile_count = max(1, int(round(v)))
        if m.tile_count > 1 and not any(m.tile_offset):
            lo, hi = m._base_bounds()
            m.tile_offset = (float(hi[0] - lo[0]) / m.tile_count, 0.0, 0.0)  # side by side along X
        m.refresh()

    def _radius(self, v: float) -> None:
        self.mode.radius_px = float(v)
        self.mode.refresh()

    def _strength(self, v: float) -> None:
        self.mode.strength = float(v)
        self.mode.refresh()

    def _pick(self, name: str) -> None:
        m = self.mode
        m.layer = name
        row = m.active_row()
        if row is not None and row["tissue"] != "surface":
            m.tissue = row["tissue"]
        m.refresh()

    def _opacity(self, v: float) -> None:
        if self.mode.layer:
            self.mode.win.send_args("sculpt_layer_set", {"layer": self.mode.layer, "opacity": float(v)})

    def _drive(self, nxt: str) -> None:
        m = self.mode
        if m.layer:
            m.win.send_args("sculpt_layer_set", {"layer": m.layer, "driver": nxt})
        else:  # no layer yet: the next stroke's new layer takes this driver
            m.driver = nxt
            m.refresh()

    def _bend(self, v: float) -> None:
        m = self.mode
        drv = ((m.active_row() or {}).get("driver") or "") if m.layer else m.driver
        if not drv or not m.base:
            return
        p = m.engine.scene.graph["nodes"][m.base]["params"]
        pose = json.loads(p.get("pose") or "{}")
        cur = list(pose.get(drv, [0.0, 0.0, 0.0]))
        cur[1] = float(v)  # the joint's local Y: the bend of a hinge such as the elbow
        pose[drv] = cur
        m.win.send_args("set_node_param", {"name": m.base, "param": "pose", "value": json.dumps(pose, sort_keys=True)})

