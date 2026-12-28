# SPDX-License-Identifier: GPL-3.0-or-later
"""Parts mode's page in the sidebar: the settings of what is picked (or of the next part), the gap, how the view shows
the parts, and the fit check with a button beside each fault that puts it right."""

from __future__ import annotations

from typing import Any

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QComboBox, QGridLayout, QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget

from ..assembly import spec as S
from ..assembly.view import COLOURS
from ..core.params import ParamSpec
from .draw_modes import _Box
from .parts_mode import TOOLS, PartsMode, mm
from .stage.components import StageButton, ui_font
from .stage.editbox import ScrubField

SHOWN = 8  # findings listed at once
MIXED = "Different"


def _mm(word: str, hi: float, step: float = 0.5, lo: float = 0.0, decimals: int = 1) -> ParamSpec:
    return ParamSpec(word, "mm", lo, hi, lo, min(hi, 200.0), step, decimals)


ANGLE = ParamSpec("Angle", "°", 0, 180, 0, 180, 1.0, 1)
# kind of part -> its settings: key, word, what it does, and the number's range (metres are shown as millimetres) or its choices
SETTINGS = {
    "panel": (
        ("t", "Thickness", "Solid all the way through; ribs behind move with it", _mm("Thickness", 500, 0.1, 0.1, 2)),
        ("corner", "Corner", "Radius of the outline's corners", _mm("Corner", 1000)),
        ("style", "Corner Shape", "Round, or cut off flat (chamfer)", (("round", "Round"), ("flat", "Flat"))),
        ("edge", "Edge Bevel", "The small bevel round the outer face that catches the light", _mm("Edge bevel", 100, 0.1, 0.0, 2)),
        ("side", "Offset", "Where the thickness goes from the base shape's surface", (("in", "Inward"), ("centre", "Both Ways"), ("out", "Outward"))),
        ("slope", "Edge Slope", "How far the sides lean in under the outer face; thick doors need it to swing past what they meet",
         ParamSpec("Edge Slope", "°", 0, 45, 0, 45, 0.5, 1)),
        ("lift", "Lift", "How far it stands off the base shape, over the panels beside it; Lay Over sets it", _mm("Lift", 5000, 0.5, 0.0, 2)),
        ("material", "Material", "What it is made of, in pictures and in simulations", tuple((m, m.replace("_", " ").title()) for m in COLOURS)),
    ),
    "bolt": (
        ("size", "Size", "Metric sizes, with their real holes and heads", tuple((k, k) for k in S.SIZES)),
        ("head", "Head", "Countersunk sits level with the panel", (("countersunk", "Countersunk"), ("socket", "Socket"), ("hex", "Hex"))),
        ("sink", "Sunk In", "How deep a socket or hex head sits in the panel (counterbore)", _mm("Sunk in", 100)),
        ("length", "Length", "0: as long as it needs", _mm("Length", 1000, 1.0)),
    ),
    "rib": (
        ("w", "Width", "Across the rib", _mm("Width", 1000, 1.0, 1.0)),
        ("depth", "Depth", "From its face to its back", _mm("Depth", 1000, 0.5, 0.5)),
        ("material", "Material", "What it is made of", tuple((m, m.replace("_", " ").title()) for m in COLOURS)),
    ),
}


class PartsBox(_Box):
    """``sync()`` shows the mode as it is; every control sends one command."""

    def __init__(self, viewport, mode: PartsMode, stage=None):
        super().__init__(viewport, stage, "stagePartsBox", 340)
        self.mode = mode
        self.title = self.text("size.md", bold=True)
        self.lay.addWidget(self.title)
        self.how = self.text()
        self.lay.addWidget(self.how)
        self.body = QWidget(self)
        self.grid = QGridLayout(self.body)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.lay.addWidget(self.body)
        self.fields: dict[str, Any] = {}  # ScrubField or QComboBox
        self._key: tuple | None = None
        self.acts = QWidget(self)
        self.button_grid = QGridLayout(self.acts)
        self.button_grid.setContentsMargins(0, 0, 0, 0)
        self.button_grid.setSpacing(2)
        self.buttons: dict[str, StageButton] = {}
        for key, word, tip, fn in (
            ("ring", "Bolt All Round", "Bolts round the picked panel, wherever a rib is behind its edge  (Shift+click with Bolt)", self._ring),
            ("ribs", "Ribs Behind", "The frame in one go: a rib behind every edge of the picked panels, or of all", self._ribs),
            ("hinge_off", "Remove Hinge", "The panel is bolted down again", self._hinge_off),
            ("over", "Lay Over", "Lifts the picked panel onto the panels it crosses, as overlapping hull plates or roof tiles lie", self._over),
            ("pair", "Open Together", "Two picked panels on hinges open at the same time, as double doors do; again: each on its own", self._pair),
            ("off", "Pull Off", "Takes the picked panels and their bolts off, and back on  (T)", self._off),
            ("mirror_x", "Mirror X", "Copies the picked parts to the other side, left and right", lambda: self._mirror("x")),
            ("mirror_y", "Mirror Y", "Copies the picked parts to the other side, front and back", lambda: self._mirror("y")),
            ("mirror_z", "Mirror Z", "Copies the picked parts to the other side, up and down", lambda: self._mirror("z")),
            ("remove", "Delete", "Takes the picked parts out  (X)", mode.remove),
        ):
            b = StageButton(word, tip, self.acts)  # never without a parent: shown so, it is a window for a moment (crashed on Windows)
            b.setObjectName(f"parts_{key}")
            b.clicked.connect(lambda _=False, fn=fn: fn())
            self.buttons[key] = b
        self.lay.addWidget(self.acts)

        self._head("All Parts")
        every = QWidget(self)
        g = QGridLayout(every)
        g.setContentsMargins(0, 0, 0, 0)
        self.gap = self._number(g, 0, "Gap", "Between every two panels; a change moves them all", _mm("Gap", 100, 0.1, 0.0, 2), lambda v: self._all({"gap": 0.001 * v}))
        self.fit = self._choice(g, 1, "Bolt Holes", "How much wider than the bolt its hole is",
                                (("close", "Close"), ("medium", "Medium"), ("free", "Free")), lambda v: self._all({"fit": v}))
        self.lay.addWidget(every)

        self._head("Looking")
        look = QWidget(self)
        g = QGridLayout(look)
        g.setContentsMargins(0, 0, 0, 0)
        tip = "Slides every part away from the others, and back together at the left end. The model stays as it is"
        self._word(g, 0, "Pull Apart", tip)
        self.apart = QSlider(Qt.Orientation.Horizontal)
        self.apart.setObjectName("parts_apart")
        self.apart.setAccessibleName("Pull Apart")
        self.apart.setToolTip(tip)
        self.apart.setRange(0, 100)
        self.apart.valueChanged.connect(lambda v: mode.pull_apart(0.01 * v))
        g.addWidget(self.apart, 0, 1)
        self.only = StageButton("Only This", "Shows the picked parts alone, close up; again: all of them  (Numpad /)", checkable=True)
        self.only.setObjectName("parts_only")
        self.only.clicked.connect(lambda _=False: mode.toggle_only())
        g.addWidget(self.only, 1, 0)
        self.xray = StageButton("See Through", "Hides the panels, so that the ribs and bolts behind show", checkable=True)
        self.xray.setObjectName("parts_xray")
        self.xray.clicked.connect(lambda _=False: mode.through(self.xray.isChecked()))
        g.addWidget(self.xray, 1, 1)
        self.lay.addWidget(look)

        self._head("Drawing")
        draw = QWidget(self)
        g = QGridLayout(draw)
        g.setContentsMargins(0, 0, 0, 0)
        self.snap = StageButton("Snap", "Pull onto edges, corners, edge middles and ribs that are near", checkable=True)
        self.snap.setObjectName("parts_snap")
        self.snap.clicked.connect(lambda _=False: self._draw_set("snap", self.snap.isChecked()))
        g.addWidget(self.snap, 0, 0)
        self.step = self._number(g, 1, "Step", "Sizes go in steps of this (0: any size)", _mm("Step", 1000, 1.0), lambda v: self._draw_set("step", 0.001 * v))
        self.turn = self._number(g, 2, "Turn", "New panels and cuts are turned by this  ([ and ])", ANGLE, self._turn)
        self.spacing = self._number(g, 3, "Bolt Spacing", "Between the bolts of Bolt All Round", _mm("Bolt spacing", 10000, 1.0, 5.0),
                                    lambda v: self._draw_set("spacing", 0.001 * v))
        self.lay.addWidget(draw)

        self._head("Fit Check")
        self.fits = self.text()
        self.fits.setObjectName("partsFit")
        self.lay.addWidget(self.fits)
        self.rows = QWidget(self)
        self.rows_lay = QVBoxLayout(self.rows)
        self.rows_lay.setContentsMargins(0, 0, 0, 0)
        self.rows_lay.setSpacing(2)
        self.lay.addWidget(self.rows)
        self.fix_all = StageButton("Fix All", "Puts right everything that has one clear answer; one undo takes it back")
        self.fix_all.setObjectName("parts_fix_all")
        self.fix_all.clicked.connect(lambda _=False: mode.fix(None))
        self.lay.addWidget(self.fix_all)
        self._listed: object = None
        self.hide()

    # -- building rows ------------------------------------------------------------------------------------------------
    def _head(self, word: str) -> None:
        h = self.text("size.sm", bold=True)
        h.setText(word)
        self.lay.addWidget(h)

    def _word(self, grid: QGridLayout, row: int, word: str, tip: str) -> None:
        lb = QLabel(word)
        lb.setFont(ui_font("size.xs"))
        lb.setToolTip(tip)
        grid.addWidget(lb, row, 0)

    def _number(self, grid: QGridLayout, row: int, word: str, tip: str, spec: ParamSpec, commit) -> ScrubField:
        self._word(grid, row, f"{word}, {spec.unit}", tip)
        f = ScrubField(spec, 0.0, word)
        f.setToolTip(f"{tip}. {f.toolTip()}")
        f.committed.connect(commit)
        grid.addWidget(f, row, 1)
        return f

    def _choice(self, grid: QGridLayout, row: int, word: str, tip: str, choices, commit) -> QComboBox:
        self._word(grid, row, word, tip)
        c = QComboBox()
        for value, name in choices:
            c.addItem(name, value)
        c.setAccessibleName(word)
        c.setToolTip(tip)
        c.activated.connect(lambda _i: commit(c.currentData()))
        grid.addWidget(c, row, 1)
        return c

    # -- acting ------------------------------------------------------------------------------------------------------------
    def _all(self, values: dict) -> None:
        self.mode.do("parts_set", parts=[], values=values)

    def _draw_set(self, key: str, value) -> None:
        self.mode.set[key] = value
        self.mode.refresh()

    def _turn(self, v: float) -> None:
        self.mode.turn = float(v) % 180.0
        self.mode.refresh()

    def _ring(self) -> None:
        for k in self.mode.chosen("panel"):
            self.mode.ring(k)

    def _ribs(self) -> None:
        self.mode.do("parts_ribs_behind", parts=self.mode.chosen("panel") or None, **{k: self.mode.set[k] for k in ("w", "depth", "material")})

    def _hinge_off(self) -> None:
        for k in self.mode.chosen("panel"):
            if (self.mode.part(k) or {}).get("hinge"):
                self.mode.do("parts_hinge", part=k, off=True)

    def _over(self) -> None:
        for k in self.mode.chosen("panel"):
            self.mode.do("parts_lay_over", part=k)

    def _pair(self) -> None:
        k, q = self.mode.chosen("panel")
        h = self.mode.data_of(k)["hinge"]
        self.mode.do("parts_hinge", part=k, edge=h["edge"], limit=h["limit"], together="" if h["with"] == q else q)

    def _off(self) -> None:
        keys = self.mode.chosen("panel")
        self.mode.do("parts_set", parts=keys, values={"off": not all(self.mode.data_of(k)["off"] for k in keys)})

    def _mirror(self, axis: str) -> None:
        self.mode.do("parts_mirror", parts=list(self.mode.picked), axis=axis)

    def _sized(self, edge: int, metres: float) -> None:
        """A box panel's width (edge 1 moves) or height (edge 2)."""
        k = self.mode.chosen("panel")[0]
        c = np.asarray(self.mode.data_of(k)["corners"], float)
        a, b = (c[0], c[1]) if edge == 1 else (c[1], c[2])
        way = (b - a) / np.linalg.norm(b - a)
        mid = 0.5 * (c[edge] + c[(edge + 1) % 4])
        self.mode.do("parts_move", part=k, edge=edge, to=(mid + (metres - np.linalg.norm(b - a)) * way).tolist())

    # -- showing -------------------------------------------------------------------------------------------------------------
    def _rebuild(self, kind: str, more: tuple) -> None:
        while self.grid.count():
            it = self.grid.takeAt(0)
            w = it.widget() if it is not None else None
            if w is not None:
                if isinstance(w, ScrubField):
                    w.flush()
                w.hide()
                w.deleteLater()
        self.fields = {}
        row = 0
        for key in more:
            if key in ("width", "height"):
                edge = 1 if key == "width" else 2
                self.fields[key] = self._number(self.grid, row, key.title(), "From seam to seam; the neighbour's edge moves along",
                                                _mm(key.title(), 100000, 1.0, 1.0), lambda v, e=edge: self._sized(e, 0.001 * v))
            elif key == "open":
                self.fields[key] = self._number(self.grid, row, "Open", "How far it is open; or drag it", ANGLE,
                                                lambda v: self.mode.do("parts_open", part=self.mode.chosen("panel")[0], angle=v))
            else:
                self.fields[key] = self._number(self.grid, row, "Opens To", "The hinge stops here", ANGLE, self._limit)
            row += 1
        for key, word, tip, what in SETTINGS.get(kind, ()):
            if isinstance(what, ParamSpec):
                self.fields[key] = self._number(self.grid, row, word, tip, what, lambda v, k=key, u=what.unit: self.mode.change({k: v if u == "°" else 0.001 * v}))
            else:
                self.fields[key] = self._choice(self.grid, row, word, tip, what, lambda v, k=key: self.mode.change({k: v}))
            row += 1

    def _limit(self, v: float) -> None:
        k = self.mode.chosen("panel")[0]
        h = self.mode.data_of(k)["hinge"]
        if h is not None:
            self.mode.do("parts_hinge", part=k, edge=h["edge"], limit=v)

    def sync(self) -> None:
        m = self.mode
        if not m.active:
            self.hide()
            return
        kind = m.settings_for()
        keys = m.chosen(kind)
        one = m.part(keys[0]) if len(keys) == 1 else None
        more: tuple = ()
        if kind == "panel" and one is not None:
            more = (*(("width", "height") if len(one["corners"]) == 4 else ()), *(("open", "limit") if one["hinge"] else ()))
        self.title.setText(m.summary() if m.picked else f"New {kind}" if kind else TOOLS[m.tool].word)
        read = m.measured() if m.tool == "ruler" else None
        self.how.setText(TOOLS[m.tool].how if read is None else self._read(read))
        self.how.setVisible(bool(self.how.text()))
        if (kind, more) != self._key:
            self._key = (kind, more)
            self._rebuild(kind, more)
        parts = [m.data_of(k) for k in keys] or [m.set]
        for key, f in self.fields.items():
            if key in ("width", "height") and one is not None:
                c = np.asarray(one["corners"], float)
                i = 0 if key == "width" else 1
                f.set_value(1000.0 * float(np.linalg.norm(c[i + 1] - c[i])))
            elif key == "open" and one is not None:
                f.set_value(float(one["open"]))
            elif key == "limit" and one is not None:
                f.set_value(float(one["hinge"]["limit"]))
            elif isinstance(f, QComboBox):
                every = {p[key] for p in parts}
                with QSignalBlocker(f):
                    f.setCurrentIndex(f.findData(parts[0][key]) if len(every) == 1 else -1)
                    f.setPlaceholderText(MIXED)
            else:
                f.set_value((1.0 if key == "slope" else 1000.0) * float(parts[0][key]))
        self.body.setVisible(bool(self.fields))
        self._act_row(m)
        a = m.data()
        self.gap.set_value(1000.0 * a["gap"])
        with QSignalBlocker(self.fit):
            self.fit.setCurrentIndex(self.fit.findData(a["fit"]))
        self.snap.setChecked(m.set["snap"])
        self.xray.setChecked(m.see_through)
        self.step.set_value(1000.0 * m.set["step"])
        self.turn.set_value(m.turn)
        self.spacing.set_value(1000.0 * m.set["spacing"])
        with QSignalBlocker(self.apart):
            self.apart.setValue(round(100 * m.apart))
        self.only.setChecked(bool(m.alone))
        self.only.setEnabled(bool(m.alone or m.picked))
        self._check_rows(m, a)
        self.adjustSize()
        self.show()

    @staticmethod
    def _read(r: dict) -> str:
        x, y, z = (mm(abs(v)) for v in r["axes"])
        out = f"{mm(r['distance'])} · X {x} · Y {y} · Z {z}"
        if "along" in r:
            out += f" · {mm(r['along'])} along the base shape"
        return out + (f" · {r['angle']:.1f}°" if "angle" in r else "")

    def _act_row(self, m: PartsMode) -> None:
        panels = m.chosen("panel")
        hinged = any(m.data_of(k)["hinge"] for k in panels)
        show = {"ring": bool(panels) and not hinged, "ribs": bool(m.data()["panels"]) and (bool(panels) or m.tool == "rib"), "hinge_off": hinged,
                "over": len(panels) == 1 and len(m.data()["panels"]) > 1, "pair": len(panels) == 2 and all(m.data_of(k)["hinge"] for k in panels),
                "off": bool(panels), "remove": bool(m.picked), **{f"mirror_{x}": bool(m.picked) for x in "xyz"}}
        if show["pair"]:
            self.buttons["pair"].setText("Open Separately" if m.data_of(panels[0])["hinge"]["with"] == panels[1] else "Open Together")
        if panels:
            self.buttons["off"].setText("Put Back" if all(m.data_of(k)["off"] for k in panels) else "Pull Off")
        while self.button_grid.count():
            self.button_grid.takeAt(0)
        i = 0
        for key, b in self.buttons.items():
            b.setVisible(show[key])
            if show[key]:
                self.button_grid.addWidget(b, i // 2, i % 2)
                i += 1
        self.acts.setVisible(i > 0)

    def _check_rows(self, m: PartsMode, a: dict) -> None:
        found = m.found["findings"]
        gaps = m.found["gaps"]
        if not a["panels"]:
            text = "Runs after every change once there is a panel."
        elif m.answered < m.asked:
            text = "Measuring…"
        elif "error" in m.found:
            text = f"Could not be measured: {m.found['error']}"
        else:
            good = sum(g["ok"] for g in gaps)
            text = f"✓ Everything fits: {good} gap{'s' if good != 1 else ''} at {mm(a['gap'])}" if not found else f"{len(found)} to look at"
            for k, s in m.found["swings"].items():
                if s["hits"] is None:
                    text += f" · {S.label(a, k)} opens freely to {s['clear']:.0f}°"
        self.fits.setText(text)
        now = [(f["text"], f["fix"]) for f in found]
        self.fix_all.setVisible(sum(bool(f["fix"]) and not f.get("warning") for f in found) > 1)
        self.rows.setVisible(bool(found))
        if now == self._listed:
            return
        self._listed = now
        while self.rows_lay.count():
            it = self.rows_lay.takeAt(0)
            w = it.widget() if it is not None else None
            if w is not None:
                w.hide()
                w.deleteLater()
        for i, f in enumerate(found[:SHOWN]):
            row = QWidget()
            lay = QHBoxLayout(row)
            lay.setContentsMargins(0, 0, 0, 0)
            word = self.text()
            word.setText(f"{i + 1}. {f['text']}")
            lay.addWidget(word, 1)
            if f["fix"]:
                b = StageButton("Keep" if f.get("warning") else "Fix", f["fix"])
                b.setObjectName("partsFix")
                b.clicked.connect(lambda _=False, f=f: self.mode.fix(f))
                lay.addWidget(b)
            self.rows_lay.addWidget(row)
        if len(found) > SHOWN:
            left = self.text()
            left.setText(f"and {len(found) - SHOWN} more")
            self.rows_lay.addWidget(left)


__all__ = ["SETTINGS", "PartsBox"]
