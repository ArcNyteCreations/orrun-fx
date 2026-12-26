# SPDX-License-Identifier: GPL-3.0-or-later
"""Paint mode's box (docs/plans/field-painter.md, UI bible v3): a glass box on the Stage's right edge, as the
Sculpt box. The brush (tool, colour, the channels it lays down, radius, flow, hardness, tip, mirror), the layer
stack with folders (top first; each row says its kind, opacity and whether it shows), Add (paint layer, fill,
folder, smart material, generator mask, image fill, material folder, filter, free materials), detail, Export with presets and AI texture.

Words, never colour alone: a layer's chip is beside its name and kind; latched buttons are amber-marked. Every
control sends a command (one undo step), the same thing an agent can do.
"""

from __future__ import annotations

import os

from PySide6.QtCore import QEvent, QPoint, QRect, Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..core.params import ParamSpec
from ..folders import home_dir
from .paint_mode import CHANNEL_WORDS, DRAWERS, FILL_BY, MOVERS, TIP_WORDS, _srgb_chip
from .sculpt_mode import col
from .stage.components import GlassFrame, StageButton, ui_font
from .stage.editbox import BOX_W, ScrubField
from .theme import TOKENS
from .stage import dialogs as DLG
from .widgets import pick_colour

RADIUS = ParamSpec("Radius", "px", 2, 600, 2, 200, 1, 0)
UNIT = ParamSpec("Value", "", 0, 1, 0, 1, 0.01, 2)
HEIGHT = ParamSpec("Height", "mm", -20, 20, -2, 2, 0.05, 2)
GLOW = ParamSpec("Glow", "", 0, 1000, 0, 50, 0.5, 1)
OPACITY = ParamSpec("Opacity", "", 0, 1, 0, 1, 0.01, 2)
STEADY = ParamSpec("Steady", "px", 0, 200, 0, 60, 1, 0)
COPIES = ParamSpec("Copies", "", 1, 64, 1, 16, 1, 0)
KIND_WORDS = {"fill": "Fill", "paint": "Paint", "folder": "Folder", "filter": "Filter"}
FILTER_WORDS = {"blur": "Blur", "sharpen": "Sharpen", "warp": "Warp", "levels": "Levels", "hue": "Hue and Saturation"}
DETAIL_WORDS = {0: "Detail: Same as Shape", -1: "Detail: Auto", 8: "Detail: Low", 16: "Detail: Medium", 32: "Detail: High"}
DETAIL_TIPS = {0: "As fine as the shape's surface already is (low on a new shape)", -1: "Fine enough for the smallest brush stroke in it",
               8: "8 texels a tile: big soft marks, least memory", 16: "16 texels a tile: 4 times the memory of Low",
               32: "32 texels a tile: small sharp marks, 16 times the memory of Low"}
MAX_ROWS = 100  # layers listed in the box
MIN_ROWS_H = 66  # px of the layer list always in sight
EXPORT_DIR = home_dir("exports", "Orrun FX/exports")


def _label(text: str, name: str, size: str = "size.xs") -> QLabel:
    lb = QLabel(text)
    lb.setObjectName(name)
    lb.setFont(ui_font(size))
    lb.setWordWrap(True)
    return lb


class ChipButton(StageButton):
    """A StageButton with a colour chip at its right end (a layer's colour, the brush colour): the words say
    what it is, the chip only adds the colour."""

    def __init__(self, text: str = "", tip: str = "", checkable: bool = False):
        super().__init__(text, tip, checkable=checkable)
        self.chip: QColor | None = None
        self.setProperty("lead", True)

    def set_chip(self, c: QColor | None) -> None:
        self.chip = c
        self.update()

    def paintEvent(self, _event) -> None:
        super().paintEvent(_event)
        if self.chip is None:
            return
        from PySide6.QtGui import QPainter, QPen

        p = QPainter(self)
        s = 14
        r = self.rect()
        p.setPen(QPen(col("edit.keyline", 0.7), 1))
        p.setBrush(self.chip)
        p.drawRect(r.right() - s - 8, r.center().y() - s // 2, s, s)
        p.end()


class PaintPanel(GlassFrame):
    """The Paint mode box. ``sync()`` re-reads the mode and places the box."""

    def __init__(self, viewport: QWidget, mode, stage=None):
        super().__init__("chrome", viewport)
        self.setObjectName("stagePaintBox")
        self.setFixedWidth(BOX_W + 130)
        self.viewport, self.mode, self.stage = viewport, mode, stage
        if stage is not None:
            self.backdrop = stage.backdrop
            stage.backdrop.panels.append(self)
        lay = QVBoxLayout(self)
        rim = int(TOKENS["rim.width"]) + 3
        lay.setContentsMargins(rim + 4, rim, rim + 4, rim)
        lay.setSpacing(int(TOKENS["space.1"]))
        head = QHBoxLayout()
        self.title = _label("", "paintBoxTitle", "size.md")
        self.title.setFont(ui_font("size.md", bold=True))
        head.addWidget(self.title, 1)
        head.addWidget(_label("Paint", "paintBoxKind"))
        lay.addLayout(head)
        unseen = QHBoxLayout()  # stays for as long as the view on screen doesn't draw paint
        self.unseen = _label("", "paintUnseen")
        self.see_btn = StageButton("Lit View", "Switch the view to Lit, which draws the paint")
        self.see_btn.setObjectName("paintSee")
        self.see_btn.clicked.connect(lambda: mode.win.set_shading("lit"))
        unseen.addWidget(self.unseen, 1)
        unseen.addWidget(self.see_btn)
        lay.addLayout(unseen)
        # tool
        tools = QGridLayout()
        tools.setSpacing(2)
        self.tool_buttons: dict[str, StageButton] = {}
        for i, (k, word, tip) in enumerate((("paint", "Brush", "Paint the lit channels along a drag"),
                             ("erase", "Eraser", "Take the active paint layer's paint away along a drag  (E)"),
                             ("pick", "Pick", "Pick the colour under the cursor  (I)"),
                             ("smudge", "Smudge", "Drag the paint already there along  (S)"),
                             ("soften", "Soften", "Blur the paint already there"),
                             ("clone", "Clone", "Copy paint from another spot: the first click, or C, sets where from"),
                             ("path", "Path", "A brush line through clicked points; Enter ends it. It stays editable"),
                             ("fill", "Fill", "Paint the whole face or region under a click"))):  # fmt: skip
            b = StageButton(word, tip, checkable=True)
            b.setObjectName(f"paintTool_{k}")
            b.clicked.connect(lambda _=False, t=k: mode.set_tool(t))
            tools.addWidget(b, i // 4, i % 4)
            self.tool_buttons[k] = b
        lay.addLayout(tools)
        self.fill_btn = StageButton("", "How far a fill spreads from the click (click to cycle)")
        self.fill_btn.setObjectName("paintFillBy")
        self.fill_btn.clicked.connect(mode.cycle_fill)
        lay.addWidget(self.fill_btn)
        # colour and the channels the brush lays down
        row = QHBoxLayout()
        row.setSpacing(2)
        self.swatch = ChipButton("", "The brush colour: click to choose")
        self.swatch.setObjectName("paintSwatch")
        self.swatch.clicked.connect(self._choose_colour)
        row.addWidget(self.swatch, 1)
        lay.addLayout(row)
        crow = QGridLayout()
        crow.setSpacing(2)
        self.chan_buttons: dict[str, StageButton] = {}
        for i, (ch, word) in enumerate(CHANNEL_WORDS.items()):
            b = StageButton(word, f"Paint {word.lower()} with this brush (lit) or leave it as it is", checkable=True)
            b.setObjectName(f"paintChannel_{ch}")
            b.clicked.connect(lambda _=False, c=ch: mode.toggle_channel(c))
            crow.addWidget(b, i // 3, i % 3)
            self.chan_buttons[ch] = b
        lay.addLayout(crow)
        g = QGridLayout()
        g.setHorizontalSpacing(int(TOKENS["space.1"]))
        self.fields: dict[str, ScrubField] = {}
        self.field_grid, self.field_labels = g, {}
        self._fields_shown: tuple = ()
        specs = (("roughness", "Roughness", UNIT), ("metal", "Metal", UNIT), ("height", "Height mm", HEIGHT),
                 ("glow", "Glow", GLOW), ("flow", "Flow", UNIT), ("hardness", "Hardness", UNIT),
                 ("strength", "Strength", UNIT), ("steady", "Steady px", STEADY), ("copies", "Copies round Z", COPIES))  # fmt: skip
        for k, word, spec in specs:
            self.field_labels[k] = _label(word, "editBoxLabel")
            f = ScrubField(spec, float(getattr(mode, k)), f"Brush {word.lower()}")
            f.setObjectName(f"paintField_{k}")
            f.committed.connect(lambda v, key=k: self._set(key, float(v)))
            self.fields[k] = f
        lay.addLayout(g)
        row = QHBoxLayout()
        row.setSpacing(2)
        row.addWidget(_label("Radius px (F)", "editBoxLabel"))
        self.radius = ScrubField(RADIUS, mode.radius_px, "Brush radius")
        self.radius.setObjectName("paintField_radius")
        self.radius.committed.connect(lambda v: self._set("radius_px", float(v)))
        row.addWidget(self.radius, 1)
        self.tip_btn = StageButton("", "Brush tip: round, square, spatter, grain, chalk (click to cycle)")
        self.tip_btn.setObjectName("paintTip")
        self.tip_btn.clicked.connect(mode.cycle_tip)
        row.addWidget(self.tip_btn, 1)
        lay.addLayout(row)
        row = QHBoxLayout()
        row.setSpacing(2)
        row.addWidget(_label("Mirror", "editBoxLabel"))
        self.mirror_buttons: dict[str, StageButton] = {}
        for a in "xyz":
            b = StageButton(a.upper(), f"Paint the mirror image across the {a.upper()} plane too"
                            + ("  (X)" if a == "x" else ""), checkable=True)  # fmt: skip
            b.setObjectName(f"paintMirror_{a}")
            b.clicked.connect(lambda _=False, k=a: mode.toggle_mirror(k))
            row.addWidget(b)
            self.mirror_buttons[a] = b
        lay.addLayout(row)
        # layers
        self.back_btn = StageButton("", "The view shows only part of the paint. Click to show all of it again")
        self.back_btn.setObjectName("paintShowAll")
        self.back_btn.clicked.connect(lambda: mode.send("paint_show", show="picture"))
        lay.addWidget(self.back_btn)
        self.nodes_btn = StageButton("Turn Into Nodes", "This paint is from an older scene. Make its layers nodes: same look")
        self.nodes_btn.setObjectName("paintToNodes")
        self.nodes_btn.clicked.connect(lambda: mode.send("paint_to_nodes"))
        lay.addWidget(self.nodes_btn)
        lay.addWidget(_label("Layers (top first; folders indent theirs)", "editBoxLabel"))
        self.rows = QWidget(self)
        self.rows_lay = QVBoxLayout(self.rows)
        self.rows_lay.setContentsMargins(0, 0, 0, 0)
        self.rows_lay.setSpacing(2)
        self.rows_view = QScrollArea(self)  # a long stack scrolls, so the box always fits between the bars
        self.rows_view.setObjectName("paintLayerScroll")
        self.rows_view.setWidgetResizable(True)
        self.rows_view.setFrameShape(QScrollArea.Shape.NoFrame)
        self.rows_view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.rows_view.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }")
        self.rows_view.setWidget(self.rows)
        lay.addWidget(self.rows_view)
        row = QHBoxLayout()
        row.setSpacing(2)
        self.add_btn = StageButton("Add", "Add a paint layer, fill, folder, smart material, mask or image")
        self.add_btn.setObjectName("paintAddMenu")
        self.add_btn.setMenu(self.add_menu())
        self.layer_btn = StageButton("Layer", "The active layer: show or hide, move, put in a folder, remove")
        self.layer_btn.setObjectName("paintLayerMenu")
        self.layer_btn.setMenu(QMenu(self))
        self.layer_btn.menu().aboutToShow.connect(self._fill_layer_menu)
        row.addWidget(self.add_btn, 1)
        row.addWidget(self.layer_btn, 1)
        row.addWidget(_label("Opacity", "editBoxLabel"))
        self.opacity = ScrubField(OPACITY, 1.0, "Active layer opacity")
        self.opacity.setObjectName("paintField_opacity")
        self.opacity.committed.connect(self._opacity)
        row.addWidget(self.opacity)
        lay.addLayout(row)
        row = QHBoxLayout()
        row.setSpacing(2)
        self.detail_btn = StageButton("", "How fine this object's paint is: finer for small marks, at more memory")
        self.detail_btn.setObjectName("paintDetailMenu")
        dm = QMenu(self)
        for k, word in DETAIL_WORDS.items():
            dm.addAction(word.split(": ")[1], lambda k=k: mode.send("paint_detail", detail=k)).setToolTip(DETAIL_TIPS[k])
        dm.setToolTipsVisible(True)
        self.detail_btn.setMenu(dm)
        self.export_btn = StageButton("Export", "Bake and write the painted object for another app")
        self.export_btn.setObjectName("paintExportMenu")
        self.export_btn.setMenu(self.export_menu())
        self.ai_btn = StageButton("AI", "AI texture: an image model you set up paints a layer (off until set up)")
        self.ai_btn.setObjectName("paintAIMenu")
        am = QMenu(self)
        am.addAction("AI Texture from a Prompt…", self.ai_texture)
        am.addAction("Set Up AI Texturing…", self.ai_setup)
        self.ai_btn.setMenu(am)
        row.addWidget(self.detail_btn, 1)
        row.addWidget(self.export_btn, 1)
        row.addWidget(self.ai_btn, 1)
        lay.addLayout(row)
        for b in self.findChildren(StageButton):  # buttons fill their row: the latch mark never covers a word
            b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        viewport.installEventFilter(self)
        self.hide()

    def eventFilter(self, obj, e) -> bool:
        if obj is self.viewport and e.type() == QEvent.Type.Resize and self.isVisible():
            QTimer.singleShot(0, self, self._fit)  # after the Stage has placed its bars
        return super().eventFilter(obj, e)

    # -- reading -------------------------------------------------------------------------------------------------
    def sync(self) -> None:
        m = self.mode
        if not m.active:
            self.hide()
            return
        self.title.setText(m.win.ops.label(m.host or m.node or ""))
        self.say_unseen()
        for k, b in self.tool_buttons.items():
            b.setChecked(k == m.tool)
        self.fill_btn.setVisible(m.tool == "fill")
        self.fill_btn.setText(f"Spreads: {FILL_BY[m.fill_by].lower()}")
        lays = m.tool in ("paint", "path", "fill")  # these lay the lit channels down; the rest have nothing to choose
        self.swatch.setVisible(lays or m.tool == "pick")
        for w in self.chan_buttons.values():
            w.setVisible(lays)
        self.tip_btn.setVisible(m.tool in ("paint", "erase", "path"))
        self._lay_fields(lays)
        self.back_btn.setVisible(m.show != "picture")
        self.back_btn.setText("Showing one layer: show everything" if m.show == "layer" else "Showing a mask: show everything")
        self.nodes_btn.setVisible(m.data_layers)
        hexc = "#" + "".join(f"{round(v * 255):02X}" for v in m.color)
        self.swatch.set_chip(QColor.fromRgbF(*m.color))
        self.swatch.setText(f"Colour {hexc}")
        for ch, b in self.chan_buttons.items():
            b.setChecked(ch in m.channels)
        for k, f in self.fields.items():
            f.set_value(float(getattr(m, k)))
        self.radius.set_value(m.radius_px)
        self.tip_btn.setText(f"Tip: {TIP_WORDS[m.tip]}")
        for a, b in self.mirror_buttons.items():
            b.setChecked(a in m.mirror)
        self._fill_rows()
        row = m.active_row()
        self.opacity.setEnabled(row is not None)
        self.layer_btn.setEnabled(row is not None)
        if row is not None:
            self.opacity.set_value(row["opacity"])
        self.detail_btn.setText(DETAIL_WORDS.get(m.detail, f"Detail: {m.detail}"))
        self.show()
        self._fit()
        QTimer.singleShot(0, self, self._fit)

    def say_unseen(self) -> None:
        """Whether the view on screen draws the paint, in words when it doesn't."""
        why = self.mode.why_unseen()
        self.unseen.setText(why)
        self.unseen.setVisible(bool(why))
        self.see_btn.setVisible(bool(why) and self.mode.can_be_seen())

    def _lay_fields(self, lays: bool) -> None:
        """Only the numbers this tool uses, three to a row."""
        m = self.mode
        use = [k for k, ch in (("roughness", "roughness"), ("metal", "metal"), ("height", "height"), ("glow", "emission"))
               if lays and ch in m.channels]  # fmt: skip
        if m.tool not in ("pick", "fill"):
            use += ["flow", "hardness"]
        if m.tool in MOVERS:
            use += ["strength"]
        if m.tool in DRAWERS:
            use += ["steady"]
        if m.tool in ("paint", "path", *MOVERS):
            use += ["copies"]
        if tuple(use) == self._fields_shown:
            return
        self._fields_shown = tuple(use)
        g = self.field_grid
        for k, f in self.fields.items():
            for w in (self.field_labels[k], f):
                g.removeWidget(w)
                w.setVisible(k in use)
        for i, k in enumerate(use):
            g.addWidget(self.field_labels[k], (i // 3) * 2, i % 3)
            g.addWidget(self.fields[k], (i // 3) * 2 + 1, i % 3)

    def _fill_rows(self) -> None:
        while self.rows_lay.count():
            it = self.rows_lay.takeAt(0)
            w = it.widget() if it is not None else None
            if w is not None:
                w.hide()
                w.deleteLater()
        rows = self.mode.rows
        new = StageButton("New paint layer (next stroke)", "The next stroke starts a new paint layer on top  (N)",
                          checkable=True)  # fmt: skip
        new.setObjectName("paintLayerNew")
        new.setChecked(self.mode.layer is None)
        new.clicked.connect(lambda: self.mode.pick_layer(None))
        self._row(new, 0)
        for r in rows[:MAX_ROWS]:
            extra = f" · {r['strokes']} stroke{'' if r['strokes'] == 1 else 's'}" if r["kind"] == "paint" else ""
            text = (f"{r['name']} · {'AI ' if r['ai'] else ''}{KIND_WORDS[r['kind']].lower()}"
                    f" · {round(r['opacity'] * 100)}%{extra}{'' if r['enabled'] else ' · hidden'}")
            b = ChipButton(text, "Make this the active layer (strokes go into a paint layer)", checkable=True)
            b.setObjectName("paintLayerRow")
            b.set_chip(_srgb_chip(r["chip"]))
            b.setChecked(r["path"] == self.mode.layer)
            b.clicked.connect(lambda _=False, p=r["path"]: self.mode.pick_layer(p))
            self._row(b, r["depth"])
        if len(rows) > MAX_ROWS:
            self.rows_lay.addWidget(_label(f"and {len(rows) - MAX_ROWS} more (paint_layers lists them all)",
                                           "editBoxLabel"))  # fmt: skip

    def _row(self, b: StageButton, depth: int) -> None:
        """A layer row across the box, a folder's layers indented under it."""
        b.setProperty("lead", True)
        b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        h = QHBoxLayout()
        h.setContentsMargins(16 * depth, 0, 0, 0)
        h.addWidget(b)
        w = QWidget(self.rows)
        w.setLayout(h)
        h.setSpacing(0)
        self.rows_lay.addWidget(w)
        w.show()  # now, not on the next round of events: the list is measured (_fit) with it

    def _fit(self) -> None:
        if not self.isVisible():
            return
        lay = self.layout()
        if lay is None:
            return
        rows = max(self.rows_lay.sizeHint().height(), 1)
        self.rows_view.setFixedHeight(rows)
        lay.activate()
        over = lay.totalHeightForWidth(self.width()) - (self._free().height() - 16)
        if over > 0:  # three rows stay in sight at the least
            self.rows_view.setFixedHeight(max(rows - over, min(rows, MIN_ROWS_H)))
        h = lay.totalHeightForWidth(self.width())
        if h > 0 and h != self.height():
            self.setFixedHeight(h)

    def _free(self) -> QRect:
        """The shot between the Stage's bars."""
        st = self.stage
        if st is not None:
            return QRect(QPoint(st.left_x(), st.top_y()), QPoint(st.right_x(), st.floor_y()))
        return self.viewport.rect().adjusted(8, 8, -8, -8)

    # -- acting --------------------------------------------------------------------------------------------------
    def _set(self, key: str, v: float) -> None:
        setattr(self.mode, key, v)
        self.mode.refresh()

    def _choose_colour(self) -> None:
        c = pick_colour(QColor.fromRgbF(*self.mode.color), self, "Brush Colour")
        if c.isValid():
            self.mode.set_color([c.redF(), c.greenF(), c.blueF()])

    def _opacity(self, v: float) -> None:
        if self.mode.layer is not None:
            self.mode.send("paint_set_layer", index=self.mode.layer, changes={"opacity": round(float(v), 3)})

    def add_menu(self) -> QMenu:
        from ..paint.generators import GENERATORS
        from ..paint.smart import builtin_names, shelf_items

        m, mode = QMenu(self), self.mode
        m.addAction("Paint Layer (Next Stroke)", lambda: mode.pick_layer(None))
        m.addAction("Fill Layer (Brush Colour)", lambda: mode.send(
            "paint_add_layer", layer={"name": "Fill", "channels": {"albedo": {"value": self._acescg()}}}))
        m.addAction("Folder", lambda: mode.send("paint_add_folder", name="Folder"))
        sm = m.addMenu("Smart Material")
        names = dict(builtin_names())

        def fill_smart() -> None:  # as it opens: a material saved a moment ago is there
            sm.clear()
            for k in sorted(names):
                sm.addAction(k.replace("_", " ").title(), lambda k=k: mode.send("paint_smart_material", name=k))
            mine = sorted(k for k, v in shelf_items().items() if v["kind"] == "material")
            if mine:
                sm.addSeparator()
            for k in mine:
                sm.addAction(f"{k} (my shelf)", lambda k=k: mode.send("paint_smart_material", name=k))

        fill_smart()
        sm.aboutToShow.connect(fill_smart)
        gm = m.addMenu("Generator Mask on the Active Layer")
        for k, (about, _d) in GENERATORS.items():
            if k == "id":
                continue
            a = gm.addAction(k.replace("_", " ").title(), lambda k=k: self._generator(k))
            a.setToolTip(about)
        fm = m.addMenu("Filter on Everything Below")
        for k, word in FILTER_WORDS.items():
            fm.addAction(word, lambda k=k: mode.send("paint_add_filter", op=k))
        m.addSeparator()
        m.addAction("Free Materials…", self.free_materials)
        m.addAction("Image Fill (Triplanar)…", lambda: self._image_fill("triplanar"))
        m.addAction("Material Folder (PBR Maps)…", self._material_folder)
        m.addAction("Save Active As Smart Material…", self._save_smart)
        return m

    def _acescg(self) -> list:
        from ..paint.core.colors import srgb_to_acescg

        import numpy as np

        return [round(float(v), 4) for v in srgb_to_acescg(np.asarray([self.mode.color]))[0]]

    def free_materials(self) -> None:
        self.mode.win.open_library("material")

    def _generator(self, kind: str) -> None:
        if self.mode.layer is None:
            self.mode.win.notice("Pick a layer first: the generator masks it", 4000)
            return
        self.mode.send("paint_add_mask", layer=self.mode.layer, mask={"kind": "generator", "params": {"type": kind}})

    def _image_fill(self, mapping: str) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Image to fill with", "", "Images (*.png *.jpg *.jpeg)")
        if f:
            self.mode.send("paint_fill_image", image=f, mapping=mapping)

    def _material_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Folder of PBR maps (Color, Roughness, Normal…)")
        if d:
            self.mode.send("paint_material_folder", folder=d)

    def _save_smart(self) -> None:
        if self.mode.layer is None:
            self.mode.win.notice("Pick the layer or folder to save first", 4000)
            return
        name = DLG.ask_name(self, "Save Smart Material", "Name on your shelf", go="Save")
        if name:
            self.mode.send("paint_save_smart", name=name, layers=[self.mode.layer])

    def _fill_layer_menu(self) -> None:
        m, mode = self.layer_btn.menu(), self.mode
        m.clear()
        row = mode.active_row()
        if row is None:
            return
        p = row["path"]
        m.addAction("Hide" if row["enabled"] else "Show",
                    lambda: mode.send("paint_set_layer", index=p, changes={"enabled": not row["enabled"]}))
        m.addAction("Move Up", lambda: self._move(p, +1))
        m.addAction("Move Down", lambda: self._move(p, -1))
        m.addAction("Put in a New Folder", lambda: mode.send("paint_add_folder", name="Folder", layers=[p]))
        m.addAction("Rename…", lambda: self._rename(p, row["name"]))
        m.addAction("Duplicate", lambda: mode.send("paint_duplicate_layer", index=p))
        m.addSeparator()
        m.addAction("Show Alone", lambda: mode.send("paint_show", show="layer", layer=p))
        a = m.addAction("Show Its Mask", lambda: mode.send("paint_show", show="mask", layer=p))
        a.setEnabled(row["masks"] > 0)
        a = m.addAction("Show Everything", lambda: mode.send("paint_show", show="picture"))
        a.setEnabled(mode.show != "picture")
        mf = m.addMenu("Filter Its Mask")
        mf.setEnabled(row["masks"] > 0)
        for k, word in FILTER_WORDS.items():
            if k != "hue":
                mf.addAction(word, lambda k=k: mode.send("paint_add_filter", op=k, mask_of=p))
        if row["node"]:
            m.addAction("Show in Node Editor", lambda: mode.win.show_node(row["node"]))
        m.addSeparator()
        m.addAction("Remove", lambda: mode.send("paint_remove_layer", index=p))

    def _move(self, path: str, step: int) -> None:
        parts = path.split(".")
        to = int(parts[-1]) + step
        if to < 0:
            return
        self.mode.send("paint_move_layer", index=path, to=".".join([*parts[:-1], str(to)]))

    def _rename(self, path: str, old: str) -> None:
        name = DLG.ask_name(self, "Rename Layer", "Name", old, "Rename")
        if name:
            self.mode.send("paint_set_layer", index=path, changes={"name": name})

    def export_menu(self) -> QMenu:
        from ..paint.export import PRESETS

        m = QMenu(self)
        for k, p in PRESETS.items():
            a = m.addAction(k.upper() if k in ("usd", "gltf") else k.capitalize(),
                            lambda k=k: self.export(k))  # fmt: skip
            a.setToolTip(str(p["about"]))
        m.addSeparator()
        self.exr_box = m.addAction("Linear Maps As EXR")
        self.exr_box.setCheckable(True)
        self.udim_box = m.addAction("UDIM Tiles (2 × 2)")
        self.udim_box.setCheckable(True)
        return m

    def export(self, preset: str) -> None:
        node = self.mode.host or self.mode.node
        if not node:
            return
        udim = 2 if self.udim_box.isChecked() and preset != "gltf" else 1
        folder = EXPORT_DIR / f"{node}_{preset}"
        self.mode.win.send_args("paint_export", {"node": node, "path": str(folder), "preset": preset,
                                                 "exr": self.exr_box.isChecked() and preset != "gltf", "udim": udim})  # fmt: skip
        self.mode.win.notice(f"Exporting to {folder}", 5000)

    # -- AI ------------------------------------------------------------------------------------------------------
    def ai_texture(self) -> None:
        from ..paint import ai

        try:
            ai.backend()
        except ai.AIError:
            self.mode.win.notice("AI texturing is off: set up a backend first (AI > Set Up AI Texturing)", 6000)
            self.ai_setup()
            return
        prompt = DLG.ask_name(self, "AI Texture", "What to paint", go="Paint", words="For example: rusty green steel, scratched.", tall=True)
        if prompt:
            self.mode.send("paint_ai_texture", prompt=prompt)

    def ai_setup(self) -> None:
        AISetup(self).open()


class AISetup(DLG.GlassDialog):
    """Preferences > AI texturing: one backend (a ComfyUI server, an HTTP image endpoint or the optional local
    model). Keys stay in an environment variable; a service on another machine needs the consent tick."""

    def __init__(self, parent=None):
        super().__init__(parent)
        from ..paint import ai

        self.setObjectName("paintAISetup")
        self.set_art("tpaint_hlt")
        self.setMinimumWidth(520)
        self.setWindowTitle("AI Texturing")
        cfg = ai.load_config()
        cur = (cfg.get("backends") or {}).get(cfg.get("default", ""), {})
        lay = QVBoxLayout(self)
        lay.addWidget(DLG.words_label("Off until you set it up. Orrastra sends depth and normal pictures of the object "
                             "(never the scene file) to the backend you pick, and paints what comes back as an "
                             "ordinary layer you can edit."))  # fmt: skip
        form = QFormLayout()
        self.name = QLineEdit(cfg.get("default", "") or "my-backend")
        self.kind = QComboBox()
        self.kind.addItems(["comfyui", "http", "local"])
        self.kind.setCurrentText(cur.get("kind", "comfyui"))
        self.url = QLineEdit(cur.get("url", "http://127.0.0.1:8188"))
        self.workflow = QLineEdit(cur.get("workflow", ""))
        self.key_env = QLineEdit(cur.get("key_env", ""))
        self.send_ok = QCheckBox("Send views of my object to this service (it is not on this computer)")
        self.send_ok.setChecked(bool(cur.get("send_ok")))
        self.url.textEdited.connect(lambda _=None: self.send_ok.setChecked(False))  # consent is for one address
        form.addRow("Name", self.name)
        form.addRow("Kind", self.kind)
        form.addRow("URL", self.url)
        form.addRow("ComfyUI workflow (API JSON)", self.workflow)
        form.addRow("Key variable (env)", self.key_env)
        lay.addLayout(form)
        lay.addWidget(self.send_ok)
        lay.addWidget(DLG.words_label("Local: install \"AI texturing (SDXL + depth ControlNet)\" in Help > Components "
                             "(optional, about 13 GB, licence with use rules you accept there)."))  # fmt: skip
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.save)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def spec(self) -> dict:
        s: dict = {"kind": self.kind.currentText()}
        if s["kind"] != "local":
            s["url"] = self.url.text().strip()
        if s["kind"] == "comfyui" and self.workflow.text().strip():
            s["workflow"] = os.path.expanduser(self.workflow.text().strip())
        if self.key_env.text().strip():
            s["key_env"] = self.key_env.text().strip()
        if self.send_ok.isChecked():
            s["send_ok"] = True
        return s

    def save(self) -> None:
        from ..paint import ai

        try:
            ai.save_backend(self.name.text().strip() or "my-backend", self.spec())
        except ai.AIError as e:
            parent = self.parent()
            win = getattr(getattr(parent, "mode", None), "win", None)
            if win is not None:
                win.notice(str(e), 6000)
            return
        self.accept()
