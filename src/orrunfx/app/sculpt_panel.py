# SPDX-License-Identifier: GPL-3.0-or-later
"""Sculpt mode's box (M3): brushes, radius and strength, falloff, stamp and mirror, the tissue the strokes land on,
the layer stack (each layer's tissue, strokes and corrective keys, the active layer's opacity) and, on a Character
Body, the corrective's driver joint and its bend.

The same glass and rules as the Edit mode box: words, never colour alone; the tissue chips say their tissue; the
layer rows say their tissue and keys. Every control sends a command, so an agent sees and undoes the same changes.
"""

from __future__ import annotations

import json

from PySide6.QtCore import QPoint, QRect, QTimer
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ..core.params import ParamSpec
from ..sculpt.brushes import BRUSH_WORDS, BRUSHES
from .stage.components import GlassFrame, StageButton, ui_font
from .stage.editbox import BOX_W, ScrubField
from .theme import TOKENS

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


def _label(text: str, name: str, size: str = "size.xs") -> QLabel:
    lb = QLabel(text)
    lb.setObjectName(name)
    lb.setFont(ui_font(size))
    lb.setWordWrap(True)
    return lb


class SculptPanel(GlassFrame):
    """The Sculpt mode box. ``sync()`` re-reads the mode and places the box."""

    def __init__(self, viewport: QWidget, mode, stage=None):
        super().__init__("chrome", viewport)
        self.setObjectName("stageSculptBox")
        self.setFixedWidth(BOX_W + 130)
        self.viewport = viewport
        self.mode = mode
        self.stage = stage
        if stage is not None:
            self.backdrop = stage.backdrop
            stage.backdrop.panels.append(self)
        lay = QVBoxLayout(self)
        rim = int(TOKENS["rim.width"]) + 3
        lay.setContentsMargins(rim + 4, rim, rim + 4, rim)
        lay.setSpacing(int(TOKENS["space.1"]))
        head = QHBoxLayout()
        self.title = _label("", "sculptBoxTitle", "size.md")
        self.title.setFont(ui_font("size.md", bold=True))
        head.addWidget(self.title, 1)
        head.addWidget(_label("Sculpt", "sculptBoxKind"))
        lay.addLayout(head)
        # brushes
        grid = QGridLayout()
        grid.setSpacing(2)
        self.brush_buttons: dict[str, StageButton] = {}
        for i, b in enumerate(BRUSHES):
            btn = StageButton(BRUSH_WORDS[b], f"{BRUSH_WORDS[b]} brush", checkable=True)
            btn.setObjectName(f"sculptBrush_{b}")
            btn.clicked.connect(lambda _=False, k=b: mode.set_brush(k))
            grid.addWidget(btn, i // 4, i % 4)  # four across: the box is wide enough for the longest word
            self.brush_buttons[b] = btn
        lay.addLayout(grid)
        # radius, strength
        sc = QGridLayout()
        sc.setHorizontalSpacing(int(TOKENS["space.1"]))
        sc.addWidget(_label("Radius px (F)", "editBoxLabel"), 0, 0)
        sc.addWidget(_label("Strength (Shift+F)", "editBoxLabel"), 0, 1)
        self.radius = ScrubField(RADIUS, mode.radius_px, "Brush radius")
        self.radius.committed.connect(self._radius)
        self.strength = ScrubField(STRENGTH, mode.strength, "Brush strength")
        self.strength.committed.connect(self._strength)
        sc.addWidget(self.radius, 1, 0)
        sc.addWidget(self.strength, 1, 1)
        lay.addLayout(sc)
        row = QHBoxLayout()
        row.setSpacing(2)
        self.falloff_btn = StageButton("", "Falloff: how the brush fades to its rim (click to cycle)")
        self.falloff_btn.setObjectName("sculptFalloff")
        self.falloff_btn.clicked.connect(lambda: mode.cycle("falloff"))
        self.stamp_btn = StageButton("", "Stamp: a pattern the brush lays down (click to cycle)")
        self.stamp_btn.setObjectName("sculptStamp")
        self.stamp_btn.clicked.connect(lambda: mode.cycle("stamp"))
        row.addWidget(self.falloff_btn, 1)
        row.addWidget(self.stamp_btn, 1)
        lay.addLayout(row)
        row = QHBoxLayout()
        row.setSpacing(2)
        row.addWidget(_label("Mirror", "editBoxLabel"))
        self.sym_buttons: dict[str, StageButton] = {}
        for a in "xyz":
            b = StageButton(a.upper(), f"Mirror strokes across the {a.upper()} plane"
                            + ("  (X)" if a == "x" else ""), checkable=True)  # fmt: skip
            b.setObjectName(f"sculptMirror_{a}")
            b.clicked.connect(lambda _=False, k=a: mode.toggle_symmetry(k))
            row.addWidget(b)
            self.sym_buttons[a] = b
        lay.addLayout(row)
        # tissues (bodies)
        self.tissue_label = _label("Tissue (1-5): a layer keeps its tissue", "editBoxLabel")
        lay.addWidget(self.tissue_label)
        trow = QHBoxLayout()
        trow.setSpacing(2)
        self.tissue_buttons: dict[str, StageButton] = {}
        for t in TISSUES:
            b = StageButton(t.capitalize(), TISSUE_TIPS[t], checkable=True)
            b.setObjectName(f"sculptTissue_{t}")
            b.clicked.connect(lambda _=False, k=t: mode.set_tissue(k))
            trow.addWidget(b)
            self.tissue_buttons[t] = b
        self.tissue_row = QWidget(self)
        self.tissue_row.setLayout(trow)
        lay.addWidget(self.tissue_row)
        # layers
        lay.addWidget(_label("Layers (first at the top)", "editBoxLabel"))
        self.rows = QWidget(self)
        self.rows_lay = QVBoxLayout(self.rows)
        self.rows_lay.setContentsMargins(0, 0, 0, 0)
        self.rows_lay.setSpacing(2)
        lay.addWidget(self.rows)
        lrow = QHBoxLayout()
        self.new_layer_btn = StageButton("New Layer", "The next stroke starts a new layer  (N)")
        self.new_layer_btn.setObjectName("sculptNewLayer")
        self.new_layer_btn.clicked.connect(mode.new_layer)
        self.opacity = ScrubField(OPACITY, 1.0, "Layer opacity")
        self.opacity.committed.connect(self._opacity)
        lrow.addWidget(self.new_layer_btn)
        lrow.addWidget(_label("Opacity", "editBoxLabel"))
        lrow.addWidget(self.opacity)
        lay.addLayout(lrow)
        # corrective
        self.corr = QWidget(self)
        cl = QGridLayout(self.corr)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.addWidget(_label("Corrective: driver joint and its bend", "editBoxLabel"), 0, 0, 1, 2)
        self.driver_btn = StageButton("", "The joint whose angle blends this layer in (click to cycle; strokes made "
                                      "with the joint bent are keyed at that angle)")  # fmt: skip
        self.driver_btn.setObjectName("sculptDriver")
        self.driver_btn.clicked.connect(self._cycle_driver)
        self.bend = ScrubField(BEND, 0.0, "Driver joint bend")
        self.bend.committed.connect(self._bend)
        cl.addWidget(self.driver_btn, 1, 0)
        cl.addWidget(self.bend, 1, 1)
        lay.addWidget(self.corr)
        self.hide()

    # -- reading -------------------------------------------------------------------------------------------
    def sync(self) -> None:
        m = self.mode
        if not m.active:
            self.hide()
            return
        self.title.setText(m.layer or "New layer")
        for b, btn in self.brush_buttons.items():
            btn.setChecked(b == m.brush)
        self.radius.set_value(m.radius_px)
        self.strength.set_value(m.strength)
        self.falloff_btn.setText(f"Falloff: {m.falloff.capitalize()}")
        self.stamp_btn.setText(f"Stamp: {m.stamp.capitalize()}")
        for a, b in self.sym_buttons.items():
            b.setChecked(a in m.symmetry)
        body = bool(m.info.get("body"))
        self.tissue_label.setVisible(body)
        self.tissue_row.setVisible(body)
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
            self.driver_btn.setText(f"Driver: {drv or 'none'}")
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
        self.place()

    def place(self) -> None:
        st = self.stage
        v = self.viewport
        if st is not None:
            free = QRect(QPoint(st.left_x(), st.top_y()), QPoint(st.right_x(), st.floor_y()))
        else:
            free = v.rect().adjusted(8, 8, -8, -8)
        x = free.right() - self.width() - 8
        y = free.top() + 8
        if self.pos() != QPoint(x, y):
            self.move(x, y)
        self.raise_()

    # -- acting --------------------------------------------------------------------------------------------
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

    def _cycle_driver(self) -> None:
        m = self.mode
        joints = [""] + [j for j in (m.info.get("joints") or []) if j != "root"]
        cur = ((m.active_row() or {}).get("driver") or "") if m.layer else m.driver
        nxt = joints[(joints.index(cur) + 1) % len(joints)] if cur in joints else ""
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

