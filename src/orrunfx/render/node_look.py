# SPDX-License-Identifier: GPL-3.0-or-later
"""How a node looks (node networks N1, approved 2026-12-14): one painter for the node editor and graph_image.

A node is an obsidian card with one cut corner (top left). Its family (seven: geometry, modify, field, emitter,
simulate, hair, output) shows as a colour AND a shape: a crest standing on the top edge, a medallion round the
icon, a glowing stripe down the left and a wash across the header; a solver's header is a solid slab (node-look
judges 2026-12-15). The name sits over the type in family-coloured caps, with B T D flags as small letter slabs (on = latch grey + amber square, like
every Gamma button). Below the header it says what it does in a sentence written from its own settings
(core/node_story.py), lists its sockets (the shape says the kind: circle geometry, square objects, diamond
field, hexagon solver, ring coupling), and ends in a footer with what came out (cyan numbers), its cook time
and a cache lamp (filled = memory, ring = disk, amber = cooking, red = broken).

Three zoom levels: ``far`` (icon, name, sockets, the one number that matters), ``mid`` (the default: sentence,
socket names, counts, time) and ``near`` (also up to three key settings to drag and a preview of the result).

Only QtGui and QtCore: the engine's ``graph_image`` draws with it off-screen (layering: render never imports
the app). Values are from the mockup renderer (judges/2026-12-14/node-graph/src/page.html).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QBrush, QColor, QFont, QFontMetricsF, QImage, QLinearGradient, QPainter, QPainterPath, QPen,
                           QPolygonF)

# -- tokens ------------------------------------------------------------------------------------------------
# The app merges these into theme.TOKENS (theme.py), so CONTRAST_PAIRS and every theme see the same values.
NODE_TOKENS = {
    "nodecard.top": "#152030", "nodecard.mid": "#0e151d", "nodecard.bottom": "#0b1118",  # obsidian body
    "nodecard.rim": "rgba(235, 245, 255, 0.16)", "nodecard.rim.lit": "rgba(235, 245, 255, 0.40)",
    "nodecard.glint": "rgba(235, 248, 255, 0.10)",  # a thin highlight just inside the lit edges
    "nodecard.rule": "rgba(255, 255, 255, 0.06)", "nodecard.footer": "rgba(0, 0, 0, 0.25)",
    "nodecard.shadow": "rgba(0, 0, 0, 0.60)", "nodecard.select": "#ffffff",
    "nodecard.value": "#f2f7fa", "nodecard.key": "#b6c6cf", "nodecard.tertiary": "#9bb0bc",
    "nodecard.flag.off": "#8b95a1", "nodecard.flag.edge": "rgba(235, 245, 255, 0.14)",
    "nodecard.flag.on": "#3a444c", "nodecard.flag.bypass": "#5b4a12", "nodecard.flag.mark": "#ff9f2e",
    "nodecard.signal": "#38e0ff",  # live numbers: counts and wire pills
    "nodecard.ok": "#41e29a", "nodecard.cooking": "#ffb347", "nodecard.error": "#ff5c60",
    "nodecard.warning": "#ffd23f",
    "nodecard.field.bed": "rgba(0, 0, 0, 0.45)", "nodecard.field.edge": "rgba(135, 152, 164, 0.55)",
    "nodecard.field.fill": "rgba(255, 255, 255, 0.10)", "nodecard.preview": "#05090d",
    "nodecard.pill": "rgba(5, 9, 13, 0.92)", "nodecard.pill.edge": "rgba(235, 245, 255, 0.18)",
    # seven families (node-look judges 2026-12-15: Rafe's card, Theo's landmarks, Vael's crests). A family shows
    # as a colour AND a shape: the crest on the top edge, the medallion round the icon. Modify and hair are
    # nudged from Rafe's mockup away from the cyan (live) and amber (latched) state colours.
    "family.geo": "#3fd494", "family.mod": "#9eb5d0", "family.fld": "#c48cff", "family.emi": "#ff6bb0",
    "family.sim": "#5c7cff", "family.hair": "#bca275", "family.out": "#eef2f7",
    "nodecard.slab.ink": "#070a0e", "nodecard.slab.sub": "#1d2530", "nodecard.medal.cut": "#06080c",
    # wires and sockets by data type
    "wire.geometry": "#4cb8ff", "wire.objects": "#00d6a3", "wire.solver": "#8a8aff", "wire.coupling": "#c7a363",
    "wire.field": "#e8913a", "wire.terrain": "#8fcf5a", "wire.terrain_feature": "#d9c27a", "wire.terrain_focus": "#c2e85a",
    "wire.layers": "#ff8fa3", "wire.mask": "#d5dbe3", "wire.texture": "#f2d14b", "wire.value": "#b7c4cf", "wire.shader": "#5fe08a",
    "wire.text": "#f0a8d0", "wire.bundle": "#7fd6d0", "wire.camera": "#c3a6ff", "wire.skin": "#e8a88c",
    "wire.plant": "#5cc46a", "wire.settlement": "#e8b06a", "wire.buildings": "#d99a5b", "wire.village": "#c9824f", "wire.building_style": "#e3c9a0", "wire.climate": "#79b8e8", "wire.own_map": "#c58cff", "wire.scatter_rule": "#d8b36a",
    "wire.other": "#a1a1a1",
    # Gamma reskin (glass-look judges, 2026-12-15): wires are neutral; cyan only while data flows (cooking); the
    # data type stays on the socket shapes and colours at each end
    "wire.idle": "rgba(196, 210, 222, 0.62)", "wire.live": "#38e0ff", "wire.halo": "rgba(5, 9, 13, 0.85)",
    "font.label": "Rajdhani, 'Segoe UI', sans-serif",
    "font.readout": "'JetBrains Mono', 'Cascadia Mono', Consolas, 'DejaVu Sans Mono', monospace",
}

# network boxes, sticky notes and wire dots (app/node_decor.py; node networks N2)
DECOR_TOKENS = {
    "box.edge": "rgba(235, 245, 255, 0.12)", "box.fill": "rgba(120, 160, 200, 0.035)",
    "box.tab": "rgba(120, 160, 200, 0.08)", "box.title": "#b6c6cf", "box.count": "#9bb0bc",
    "box.bar": "#0e151d",  # a folded box's body
    "note.paper": "#e9dfb8", "note.amber": "#f2cf94", "note.cyan": "#c4e3ec", "note.grey": "#cfd5da",
    "note.text": "#1b1f22", "note.shadow": "rgba(0, 0, 0, 0.50)",
    "dot.edge": "rgba(0, 0, 0, 0.75)",
    # zones (N4): the tinted region behind a zone's start, body and end, and its header line
    "zone.fill": "rgba(76, 184, 255, 0.045)", "zone.edge": "rgba(76, 184, 255, 0.30)",
    "zone.sim.fill": "rgba(92, 124, 255, 0.06)", "zone.sim.edge": "rgba(92, 124, 255, 0.30)",
    # a zone's corners: bold brackets, so a sim zone is a landmark from far out (Theo, node-look judges)
    "zone.bracket": "rgba(158, 181, 208, 0.85)", "zone.sim.bracket": "#5c7cff",
    "zone.title": "#a9d4ec", "zone.count": "#4cb8ff", "zone.note": "#8fa6b3", "zone.broken": "#ff7a6e",
}  # fmt: skip
# text on the card that must stay readable: (text, background, ratio), checked in tests/app/test_design_system.py
NODE_CONTRAST = [
    ("nodecard.value", "nodecard.bottom", 4.5), ("nodecard.key", "nodecard.bottom", 4.5),
    ("nodecard.tertiary", "nodecard.bottom", 4.5), ("nodecard.signal", "nodecard.bottom", 4.5),
    ("nodecard.error", "nodecard.bottom", 4.5), ("nodecard.flag.off", "nodecard.top", 4.5),
    ("nodecard.value", "nodecard.flag.on", 4.5), ("nodecard.value", "nodecard.flag.bypass", 4.5),
    ("nodecard.flag.mark", "nodecard.flag.on", 3.0), ("nodecard.ok", "nodecard.bottom", 3.0),
    ("nodecard.cooking", "nodecard.bottom", 3.0), ("nodecard.warning", "nodecard.bottom", 4.5),
]

LODS = ("far", "mid", "near")
# Node positions in a scene are in graph units, laid out (auto_layout, _free_spot, older files) for the small
# boxes of the first editor. These nodes are bigger, so drawings spread the same layout by these factors (the
# editor divides again when it reports a move): old scenes open without overlaps; the scene format is unchanged.
SPREAD = (2.0, 2.4)
# a node's kind (its category; a source node's kind is "object") -> one of seven families
FAMILY = {"geometry": "geo", "terrain": "geo", "modify": "mod", "attribute": "mod", "value": "mod", "text": "mod", "windows": "geo", "material": "fld", "field": "fld", "paint": "fld", "object": "emi", "collider": "emi",
          "particles": "emi", "effects": "emi", "plants": "geo", "village": "geo", "scatter": "geo", "gas": "sim", "zone": "sim", "simulation": "sim", "solver": "sim", "hair": "hair", "camera": "mod", "skin": "fld",
          "output": "out", "asset": "out", "subnet": "out"}
FAMILY_WORD = {"geo": "Geometry", "mod": "Modify", "fld": "Field", "emi": "Emitter", "sim": "Simulate", "hair": "Hair",
               "out": "Output"}
# the medallion round the icon, and the crest on the top edge: the family as a shape, so colour never carries
# it alone (colour-blind people, the 50k overview where the words are gone)
MEDAL = {"geo": "square", "mod": "circle", "fld": "diamond", "emi": "triangle", "sim": "hexagon", "hair": "capsule",
         "out": "octagon"}
CREST = {"geo": "slab", "mod": "teeth", "fld": "scallop", "emi": "saw", "sim": "tier", "hair": "comb", "out": "arrow"}
UNIT_WORD = {"points": "pts", "faces": "faces", "pieces": "pieces", "objects": "objects", "solvers": "solvers"}
UNIT_ONE = {"points": "pt", "faces": "face", "pieces": "piece", "objects": "object", "solvers": "solver"}


def unit_word(kind: str, n: float) -> str:
    return (UNIT_ONE if n == 1 else UNIT_WORD).get(kind, kind)

# sizes in scene units (1 unit = 1 px at 100 %). Text never goes under 12 px at 100 % (Gamma floor).
W = {"far": 172.0, "mid": 232.0, "near": 232.0}
CUT = 9.0  # the one cut corner, top left
HEAD = {"far": 30.0, "mid": 42.0, "near": 42.0}  # mid/near: the name over the type in family colour
ROW = {"far": 11.0, "mid": 19.0, "near": 19.0}  # socket rows
FOOT = 22.0
PAD = 10.0
SOCKET = 14.0  # big enough that the shape (circle, square, diamond, hexagon, ring) reads at mid zoom
FLAG_W, FLAG_H, FLAG_GAP = 15.0, 18.0, 2.0
SCRUB_H = 26.0
PREVIEW_H = 88.0
STORY_LINES = {"far": 0, "mid": 0, "near": 2}  # title only at mid; the sentence is the hover card (Gamma reskin)
ERROR_LINES = 2  # a broken node still says why, in red, at every level but far
STRIPE = 5.0  # the family stripe down the left side
MEDAL_D = 22.0  # the medallion's size (the icon inside is 13)
CREST_H = {"far": 5.0, "mid": 7.0, "near": 7.0}
SIZES = {"title": 16, "type": 12, "story": 14, "io": 13, "foot": 12, "flag": 12, "param": 13, "field": 12,
         "pill": 12, "far.title": 16, "far.foot": 14}


_COLOURS: dict[str, QColor] = {}  # token text -> parsed colour (painting asks for the same few dozen per card)
_FONTS: dict[tuple, QFont] = {}


def colour(tokens: dict, key: str) -> QColor:
    """A token as a QColor (``rgba(r, g, b, a)`` or ``#rrggbb``). A copy: callers may change its alpha."""
    v = str(tokens.get(key, NODE_TOKENS.get(key, "#ff00ff")))
    c = _COLOURS.get(v)
    if c is None:
        if v.startswith("rgba"):
            r, g, b, a = (float(x) for x in v[v.index("(") + 1:v.index(")")].split(","))
            c = QColor(int(r), int(g), int(b))
            c.setAlphaF(a)
        else:
            c = QColor(v)
        if len(_COLOURS) > 4096:
            _COLOURS.clear()
        _COLOURS[v] = c
    return QColor(c)


def font(tokens: dict, size: float, *, mono: bool = False, bold: bool = False) -> QFont:
    spec = str(tokens.get("font.readout" if mono else "font.label", NODE_TOKENS["font.readout" if mono else "font.label"]))
    key = (spec, max(1, int(round(size))), mono, bold)
    f = _FONTS.get(key)
    if f is None:
        f = _FONTS[key] = _make_font(spec, size, mono, bold)
    return QFont(f)  # a copy: callers may change it


def _make_font(spec: str, size: float, mono: bool, bold: bool) -> QFont:
    fams = [f.strip().strip("'\"") for f in spec.split(",")]
    f = QFont()
    f.setFamilies([x for x in fams if x and x not in ("sans-serif", "monospace")])
    f.setStyleHint(QFont.StyleHint.Monospace if mono else QFont.StyleHint.SansSerif)
    f.setPixelSize(max(1, int(round(size))))
    f.setWeight(QFont.Weight.Bold if bold else QFont.Weight.DemiBold if not mono else QFont.Weight.Normal)
    return f


def short_count(n: float) -> str:
    """384, 4.6k, 92k, 1.2M: footer and wire numbers."""
    n = float(n)
    for div, suf in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(n) >= div:
            v = n / div
            return (f"{v:.1f}" if v < 10 else f"{v:.0f}") + suf
    return f"{n:.0f}"


def family(node: dict) -> str:
    return FAMILY.get(node.get("kind", ""), "mod")


def is_solver(node: dict) -> bool:
    """A solver is a landmark (Theo): its header is a solid slab of its family colour."""
    kinds = node.get("socket_types", {})
    return node.get("kind") == "solver" or any(kinds.get(o) == "solver" for o in node.get("outputs", ()))


def medal_path(shape: str, c: QPointF, d: float) -> QPainterPath:
    """The medallion: a family shape round the icon, ``d`` across, centred on ``c``."""
    r = d / 2.0
    x, y = c.x(), c.y()
    path = QPainterPath()
    if shape == "square":
        path.addRoundedRect(QRectF(x - r * 0.86, y - r * 0.86, r * 1.72, r * 1.72), 2.5, 2.5)
    elif shape == "circle":
        path.addEllipse(c, r * 0.95, r * 0.95)
    elif shape == "capsule":
        path.addRoundedRect(QRectF(x - r * 0.6, y - r, r * 1.2, 2 * r), r * 0.6, r * 0.6)
    else:
        pts = {"diamond": [(0, -1), (1, 0), (0, 1), (-1, 0)],
               "triangle": [(0, -1), (0.98, 0.82), (-0.98, 0.82)],
               "hexagon": [(0, -1), (0.87, -0.5), (0.87, 0.5), (0, 1), (-0.87, 0.5), (-0.87, -0.5)],
               "octagon": [(-0.4, -0.95), (0.4, -0.95), (0.95, -0.4), (0.95, 0.4), (0.4, 0.95), (-0.4, 0.95),
                           (-0.95, 0.4), (-0.95, -0.4)]}[shape]
        path.addPolygon(QPolygonF([QPointF(x + px * r, y + py * r) for px, py in pts]))
        path.closeSubpath()
    return path


def crest_path(kind: str, x0: float, x1: float, h: float) -> QPainterPath:
    """The crest (Vael): the family's shape standing on the card's top edge (y = 0 up to -h), x0..x1."""
    w = max(1.0, x1 - x0)
    pts: list[tuple[float, float]] = [(x0, 0.0)]
    if kind == "slab":
        pts += [(x0, -h), (x1, -h)]
    elif kind == "teeth":
        n = max(3, round(w / 22))
        t = w / n
        for i in range(n):
            a = x0 + i * t
            pts += [(a, -h), (a + t * 0.55, -h), (a + t * 0.55, 0.0), (a + t, 0.0)]
    elif kind == "saw":
        n = max(3, round(w / 18))
        t = w / n
        for i in range(n):
            a = x0 + i * t
            pts += [(a + t * 0.5, -h), (a + t, 0.0)]
    elif kind == "tier":
        m = w * 0.18
        pts += [(x0, -h * 0.45), (x0 + m, -h * 0.45), (x0 + m, -h), (x1 - m, -h), (x1 - m, -h * 0.45),
                (x1, -h * 0.45)]
    elif kind == "comb":
        n = max(6, round(w / 7))
        t = w / n
        for i in range(n):
            a = x0 + i * t
            pts += [(a + t * 0.3, -h), (a + t * 0.6, -h), (a + t * 0.9, 0.0)]
    elif kind == "arrow":
        pts += [(x0, -h), (x1 - h * 2.5, -h)]
    if kind == "scallop":  # waves: curves, not a polygon
        n = max(3, round(w / 26))
        t = w / n
        path = QPainterPath(QPointF(x0, 0.0))
        for i in range(n):
            a = x0 + i * t
            path.quadTo(QPointF(a + t / 2, -h * 1.9), QPointF(a + t, 0.0))
        path.closeSubpath()
        return path
    pts.append((x1, 0.0))
    path = QPainterPath()
    path.addPolygon(QPolygonF([QPointF(x, y) for x, y in pts]))
    path.closeSubpath()
    return path


def paint_crest(p: QPainter, node: dict, lay: Layout, t: dict, h: float, glow: bool = True) -> None:
    fam = colour(t, f"family.{family(node)}")
    path = crest_path(CREST[family(node)], CUT + 10, lay.w - 8, h)
    if glow:
        halo = QColor(fam)
        halo.setAlphaF(0.30)
        p.setPen(QPen(halo, 3.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
    p.setPen(Qt.PenStyle.NoPen)
    p.fillPath(path, fam)
    lit = QColor(255, 255, 255, 120)
    p.setPen(QPen(lit, 0.8))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(path)


def paint_medal(p: QPainter, node: dict, c: QPointF, t: dict, d: float = MEDAL_D, slab: bool = False) -> None:
    """The medallion with the type's icon inside: family colour on the card, dark on a solver's slab."""
    fam = colour(t, f"family.{family(node)}")
    ink = colour(t, "nodecard.slab.ink") if slab else fam
    path = medal_path(MEDAL[family(node)], c, d)
    fill = QColor(ink)
    fill.setAlphaF(0.22 if slab else 0.16)
    p.setBrush(fill)
    p.setPen(QPen(ink, 1.5))
    p.drawPath(path)
    s = d * 0.6
    paint_icon(p, icon_name(node), QPointF(c.x() - s / 2, c.y() - s / 2), ink, s)


def main_counts(status: dict, node: dict) -> list[tuple[str, int]]:
    """The counts the footer shows: the first output's, largest kinds first (up to two)."""
    counts = status.get("counts") or {}
    for out in node.get("outputs", []):
        c = counts.get(out)
        if c:
            order = ("pieces", "bodies", "objects", "points", "faces", "solvers")
            return [(k, c[k]) for k in order if k in c][:2]
    return []


def wire_count(status: dict, output: str) -> tuple[int, str] | None:
    """The number a wire carries (its largest count) and its unit word, or None when nothing is known."""
    c = (status.get("counts") or {}).get(output)
    if not c:
        return None
    k = max(c, key=lambda x: c[x])
    return int(c[k]), k


def wire_width(n: int | None) -> float:
    """Thicker for more elements: log scale, 1.6 px for a few up to 5 px for millions."""
    if not n:
        return 1.6
    return max(1.6, min(5.0, 1.2 + 0.62 * math.log10(1 + n)))


# -- icons (16 x 16 boxes, stroked) -------------------------------------------------------------------------
def _poly(*pts, closed=False):
    return ("poly", pts, closed)


ICONS: dict[str, list] = {
    "box": [_poly((3, 5), (8, 2), (13, 5), (13, 11), (8, 14), (3, 11), closed=True), _poly((3, 5), (8, 8), (13, 5)),
            _poly((8, 8), (8, 14))],
    "grid": [("rect", 2, 2, 12, 12), _poly((6, 2), (6, 14)), _poly((10, 2), (10, 14)), _poly((2, 6), (14, 6)),
             _poly((2, 10), (14, 10))],
    "copy": [("rect", 2, 6, 6, 6), _poly((6, 6), (6, 2), (12, 2), (12, 8), (8, 8)), ("dot", 13, 13, 1.6)],
    "crack": [("rect", 2, 2, 12, 12), _poly((7, 2), (9, 7), (5, 10), (8, 14)), _poly((9, 7), (14, 8))],
    "dice": [("rect", 2, 2, 12, 12), ("dot", 5.5, 5.5, 1.2), ("dot", 8, 8, 1.2), ("dot", 10.5, 10.5, 1.2)],
    "glue": [_poly((3, 8), (13, 8)), _poly((5, 5), (5, 11)), _poly((11, 5), (11, 11))],
    "solver": [("circle", 8, 8, 5.5), _poly((8, 4), (8, 8), (11, 10))],
    "wave": [_poly((1, 10), (4, 6.5), (7, 10), (10, 13), (13, 10)), _poly((1, 6), (4, 3.5), (7, 6))],
    "out": [_poly((3, 3), (10, 3), (13, 8), (10, 13), (3, 13), closed=True)],
    "asset": [_poly((8, 1), (14, 4.5), (14, 11.5), (8, 15), (2, 11.5), (2, 4.5), closed=True),
              _poly((2, 4.5), (8, 8), (14, 4.5)), _poly((8, 8), (8, 15))],
    "points": [("dot", 3, 4, 1.4), ("dot", 9, 3, 1.4), ("dot", 13, 8, 1.4), ("dot", 5, 10, 1.4), ("dot", 10, 13, 1.4)],
    "mesh": [_poly((2, 12), (8, 3), (14, 12), closed=True), _poly((5, 7.5), (11, 7.5)), _poly((8, 3), (8, 12))],
    "move": [_poly((2, 8), (14, 8)), _poly((8, 2), (8, 14)), _poly((11, 5), (14, 8), (11, 11)),
             _poly((5, 5), (2, 8), (5, 11))],
    "shape": [("circle", 8, 8, 5.5), _poly((3, 8), (13, 8))],
    "hair": [_poly((3, 14), (4, 8), (3, 2)), _poly((8, 14), (9, 8), (8, 2)), _poly((13, 14), (12, 8), (13, 2))],
    "tag": [_poly((2, 2), (9, 2), (14, 8), (8, 14), (2, 8), closed=True), ("dot", 5.5, 5.5, 1.3)],
    "smoke": [("circle", 6, 10, 3.5), ("circle", 10, 6, 3.5)],
    "mesh.field": [("rect", 3, 3, 10, 10), _poly((3, 8), (13, 8)), _poly((8, 3), (8, 13))],
    "loop": [_poly((3, 10), (3, 5), (12, 5)), _poly((10, 3), (12, 5), (10, 7)), _poly((13, 6), (13, 11), (4, 11)),
             _poly((6, 9), (4, 11), (6, 13))],
    "each": [("dot", 3, 8, 1.4), ("dot", 8, 8, 1.4), ("dot", 13, 8, 1.4), _poly((2, 4), (14, 4)),
             _poly((2, 12), (14, 12))],
    "clock": [("circle", 8, 8, 5.5), _poly((8, 4.5), (8, 8), (10.5, 9.5)), _poly((2, 2), (4, 4))],
    "disk": [_poly((3, 2), (11, 2), (14, 5), (14, 14), (3, 14), closed=True), ("rect", 5, 2, 6, 4),
             ("rect", 5, 9, 7, 5)],
}
TYPE_ICON = {
    "grid": "grid", "box_mesh": "box", "sphere_mesh": "shape", "line": "mesh", "fracture": "crack",
    "breakable": "crack", "glue": "glue", "randomize": "dice", "attribute_randomize": "dice",
    "set_density": "dice", "copy_to_points": "copy", "array": "copy", "field_array": "copy",
    "field_radial": "copy", "field_copy_to_points": "copy", "scatter": "points", "objects_to_points": "points",
    "fluid_block": "wave", "fluid_emitter": "wave", "transform": "move", "transform_geometry": "move",
    "field_transform": "move", "geometry_move": "move", "field_move": "move", "gas_domain": "smoke", "gas_source": "smoke", "pyro_preset": "smoke", "weather": "smoke",
    "output": "out", "attribute_create": "tag", "attribute_delete": "tag", "attribute_promote": "tag",
    "group_create": "tag", "field_to_mesh": "mesh.field", "sound_material": "tag",
    "foreach_begin": "each", "foreach_end": "each", "repeat_begin": "loop", "repeat_end": "loop",
    "sim_begin": "clock", "sim_end": "clock", "particle_step": "points", "bake": "disk",
    **{k: "smoke" for k in ("gas_volume", "gas_emit", "gas_advect", "gas_buoyancy", "gas_vorticity", "gas_diffuse",
                            "gas_project", "gas_dissipate")},
    **{k: "wave" for k in ("force_wind", "force_fan", "force_point", "force_vortex", "force_drag", "force_objects", "force")},
    **{k: "points" for k in ("particle_source", "particle_attract", "particle_collide", "particle_kill",
                             "particle_follow_gas", "flock", "flock_fight")},
}
FAMILY_ICON = {"emi": "box", "mod": "move", "geo": "mesh", "fld": "shape", "sim": "solver", "out": "out",
               "hair": "hair"}
KIND_ICON = {"asset": "asset", "subnet": "copy", "zone": "loop"}  # kinds that share a family but not an icon


def icon_name(node: dict) -> str:
    kind = node.get("kind", "")
    return TYPE_ICON.get(node.get("type", ""), KIND_ICON.get(kind) or FAMILY_ICON.get(family(node), "box"))


def paint_icon(p: QPainter, name: str, at: QPointF, c: QColor, size: float = 16.0) -> None:
    s = size / 16.0
    p.save()
    p.translate(at)
    p.scale(s, s)
    p.setPen(QPen(c, 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.setBrush(Qt.BrushStyle.NoBrush)
    for op in ICONS.get(name, ICONS["box"]):
        if op[0] == "poly":
            poly = QPolygonF([QPointF(x, y) for x, y in op[1]])
            if op[2]:
                p.drawPolygon(poly)
            else:
                p.drawPolyline(poly)
        elif op[0] == "rect":
            p.drawRect(QRectF(op[1], op[2], op[3], op[4]))
        elif op[0] == "circle":
            p.drawEllipse(QPointF(op[1], op[2]), op[3], op[3])
        elif op[0] == "dot":
            p.save()
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(c)
            p.drawEllipse(QPointF(op[1], op[2]), op[3], op[3])
            p.restore()
    p.restore()


# -- sockets -----------------------------------------------------------------------------------------------
SOCKET_SHAPE = {"geometry": "circle", "objects": "square", "field": "diamond", "solver": "hexagon",
                "coupling": "ring", "terrain": "triangle", "terrain_feature": "pentagon", "terrain_focus": "pin",
                "layers": "arrow", "mask": "spark", "texture": "star", "value": "drop", "shader": "plus", "text": "letter", "bundle": "stack",
                "plant": "leaf", "climate": "dome", "own_map": "flag", "scatter_rule": "funnel", "camera": "lens", "skin": "face"}


def socket_path(kind: str, c: QPointF, size: float = SOCKET) -> QPainterPath:
    r = size / 2.0
    path = QPainterPath()
    shape = SOCKET_SHAPE.get(kind, "circle")
    if shape == "square":
        path.addRoundedRect(QRectF(c.x() - r, c.y() - r, size, size), 2, 2)
    elif shape == "diamond":
        r *= 1.12
        path.addPolygon(QPolygonF([QPointF(c.x(), c.y() - r), QPointF(c.x() + r, c.y()), QPointF(c.x(), c.y() + r),
                                   QPointF(c.x() - r, c.y())]))
        path.closeSubpath()
    elif shape == "triangle":
        r *= 1.15
        path.addPolygon(QPolygonF([QPointF(c.x(), c.y() - r), QPointF(c.x() + r, c.y() + r * 0.8),
                                   QPointF(c.x() - r, c.y() + r * 0.8)]))
        path.closeSubpath()
    elif shape == "pin":  # points at a place on the ground
        path.addPolygon(QPolygonF([QPointF(c.x() + x, c.y() + y) for x, y in ((-0.6 * r, -r), (0.6 * r, -r), (r, -0.3 * r), (0.0, 1.1 * r), (-r, -0.3 * r))]))
        path.closeSubpath()
    elif shape == "pentagon":
        r *= 1.08
        path.addPolygon(QPolygonF([QPointF(c.x() + r * math.cos(a), c.y() + r * math.sin(a))
                                   for a in (-math.pi / 2 + i * 2 * math.pi / 5 for i in range(5))]))
        path.closeSubpath()
    elif shape == "hexagon":
        path.addPolygon(QPolygonF([QPointF(c.x() + r * math.cos(a), c.y() + r * math.sin(a))
                                   for a in (i * math.pi / 3 for i in range(6))]))
        path.closeSubpath()
    elif shape in ("spark", "star"):  # four or five points
        n = 4 if shape == "spark" else 5
        r *= 1.25
        path.addPolygon(QPolygonF([QPointF(c.x() + q * math.cos(a), c.y() + q * math.sin(a))
                                   for a, q in ((-math.pi / 2 + i * math.pi / n, r if i % 2 == 0 else 0.5 * r)
                                                for i in range(2 * n))]))
        path.closeSubpath()
    elif shape == "drop":  # a small tag pointing the way its number goes
        k = 0.8 * r
        path.addPolygon(QPolygonF([QPointF(c.x() + x, c.y() + y) for x, y in ((-k, -k), (0.2 * r, -k), (r, 0.0), (0.2 * r, k), (-k, k))]))
        path.closeSubpath()
    elif shape == "plus":
        k = 0.38 * r
        path.addPolygon(QPolygonF([QPointF(c.x() + x, c.y() + y) for x, y in (
            (-k, -r), (k, -r), (k, -k), (r, -k), (r, k), (k, k), (k, r), (-k, r), (-k, k), (-r, k), (-r, -k), (-k, -k))]))
        path.closeSubpath()
    elif shape == "letter":  # a T
        k, h = 0.34 * r, 0.3 * r
        path.addPolygon(QPolygonF([QPointF(c.x() + x, c.y() + y) for x, y in ((-r, -r), (r, -r), (r, -h), (k, -h), (k, r), (-k, r), (-k, -h), (-r, -h))]))
        path.closeSubpath()
    elif shape == "stack":  # two bars: several things in one wire
        for y in (-r, 0.2 * r):
            path.addRect(QRectF(c.x() - r, c.y() + y, size, 0.8 * r))
    elif shape == "leaf":  # pointed at both ends, leaning right
        side = [(math.sin(t) * 0.62 * r, -math.cos(t) * 1.15 * r) for t in (i * math.pi / 8 for i in range(9))]
        turned = [((x - y) * 0.7071, (x + y) * 0.7071) for x, y in side + [(-x, y) for x, y in reversed(side[1:-1])]]
        path.addPolygon(QPolygonF([QPointF(c.x() + x, c.y() + y) for x, y in turned]))
        path.closeSubpath()
    elif shape == "dome":  # half a sun over the horizon
        path.addPolygon(QPolygonF([QPointF(c.x() - r * math.cos(t), c.y() + 0.5 * r - 1.3 * r * math.sin(t)) for t in (i * math.pi / 10 for i in range(11))]))
        path.closeSubpath()
    elif shape == "flag":  # with a notch, as on a map
        path.addPolygon(QPolygonF([QPointF(c.x() + x * r, c.y() + y * r) for x, y in ((-1.0, -0.8), (1.0, -0.8), (0.4, 0.0), (1.0, 0.8), (-1.0, 0.8))]))
        path.closeSubpath()
    elif shape == "funnel":  # it lets some places through
        path.addPolygon(QPolygonF([QPointF(c.x() + x * r, c.y() + y * r) for x, y in ((-1.0, -0.9), (1.0, -0.9), (0.3, 0.1), (0.3, 1.0), (-0.3, 1.0), (-0.3, 0.1))]))
        path.closeSubpath()
    elif shape == "lens":  # a camera seen from the side: a body and its lens
        path.addPolygon(QPolygonF([QPointF(c.x() + x * r, c.y() + y * r) for x, y in (
            (-1.0, -0.62), (0.2, -0.62), (0.2, -0.2), (1.0, -0.8), (1.0, 0.8), (0.2, 0.2), (0.2, 0.62), (-1.0, 0.62))]))
        path.closeSubpath()
    elif shape == "face":  # a head seen from the front: wide at the top, narrow at the chin
        path.addPolygon(QPolygonF([QPointF(c.x() + x * r, c.y() + y * r) for x, y in (
            (-0.5, -1.0), (0.5, -1.0), (0.95, -0.45), (0.8, 0.35), (0.3, 1.05), (-0.3, 1.05), (-0.8, 0.35), (-0.95, -0.45))]))
        path.closeSubpath()
    elif shape == "arrow":  # up the stack
        k = 0.45 * r
        path.addPolygon(QPolygonF([QPointF(c.x() + x, c.y() + y) for x, y in (
            (0.0, -r), (r, 0.0), (k, 0.0), (k, r), (-k, r), (-k, 0.0), (-r, 0.0))]))
        path.closeSubpath()
    else:
        path.addEllipse(c, r, r)
    return path


def paint_socket(p: QPainter, kind: str, c: QPointF, tokens: dict, faded: bool = False, ring: bool = False) -> None:
    col = colour(tokens, f"wire.{kind}" if f"wire.{kind}" in NODE_TOKENS else "wire.other")
    if faded:
        col.setAlphaF(0.3)
    path = socket_path(kind, c)
    if SOCKET_SHAPE.get(kind) == "ring":
        p.setPen(QPen(col, 2.5))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(c, SOCKET / 2 - 1.2, SOCKET / 2 - 1.2)
    else:
        p.setPen(QPen(colour(tokens, "nodecard.medal.cut"), 2.0))  # a dark outline: the shape reads on any card
        p.setBrush(col)
        p.drawPath(path)
    if ring:  # a wire being drawn can land here
        p.setPen(QPen(colour(tokens, "nodecard.value"), 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(c, SOCKET / 2 + 3, SOCKET / 2 + 3)


# -- layout ------------------------------------------------------------------------------------------------
@dataclass
class Layout:
    """Where everything on one node goes at one zoom level, in the node's own coordinates."""

    lod: str
    w: float
    h: float
    head: QRectF
    story: QRectF | None
    story_lines: list = field(default_factory=list)  # [[ [text, bold], ... ], ...] one list of runs per line
    params: list = field(default_factory=list)  # [(name, label, row rect, field rect)]
    preview: QRectF | None = None
    io_top: float = 0.0
    row: float = 19.0
    inputs: dict = field(default_factory=dict)  # socket name -> centre
    outputs: dict = field(default_factory=dict)
    foot: QRectF | None = None
    flags: dict = field(default_factory=dict)  # flag -> slab rect
    specs: dict = field(default_factory=dict)  # param -> its spec (describe_node_types), for the scrub fields


_UNITS = {"m", "mm", "cm", "s", "ms", "kg", "kg/m³", "m/s", "N", "Pa", "Hz", "fps"}


def wrap(parts: list, width: float, fm: QFontMetricsF, fmb: QFontMetricsF, max_lines: int) -> list:
    """Word-wrap ``[[text, bold], ...]`` into at most ``max_lines`` lines; the last one ends in … if cut."""
    words: list[tuple[str, bool]] = []
    for text, bold in parts:
        for i, w in enumerate(text.split(" ")):
            if i:
                words.append((" ", False))
            if w:
                words.append((w, bool(bold)))
    # keep a unit on the line of its number ("(1.2, 0.6, 1) m", "3 000 kg/m³"): no lone "m" on the next line
    i = 2
    while i < len(words):
        w, b = words[i]
        prev = words[i - 2][0]
        if words[i - 1][0] == " " and w in _UNITS and prev and (prev[-1].isdigit() or prev[-1] == ")"):
            words[i - 2:i + 1] = [(prev + " " + w, words[i - 2][1])]
            continue
        i += 1
    lines: list[list] = [[]]
    x = 0.0
    for w, b in words:
        adv = (fmb if b else fm).horizontalAdvance(w)
        if w == " ":
            if lines[-1]:
                lines[-1].append([w, b])
                x += adv
            continue
        if x + adv > width and lines[-1]:
            while lines[-1] and lines[-1][-1][0] == " ":
                lines[-1].pop()
            lines.append([])
            x = 0.0
        lines[-1].append([w, b])
        x += adv
    lines = [ln for ln in lines if ln]
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        last = lines[-1]
        last.append(["…", False])
        while sum((fmb if b else fm).horizontalAdvance(t) for t, b in last) > width and len(last) > 1:
            last.pop(-2)
    return lines


def key_params(node: dict, ntype: dict | None, limit: int = 3) -> list[str]:
    """Up to three settings to scrub on the node: its first plain numbers (no vectors, choices or text)."""
    specs = (ntype or {}).get("params", {})
    out = []
    for k, v in node.get("params", {}).items():
        s = specs.get(k)
        if s is None or s.get("vector") or s.get("choices") or s.get("text") or s.get("toggle"):
            continue
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out.append(k)
        if len(out) == limit:
            break
    return out


def layout(node: dict, status: dict, lod: str, tokens: dict, ntype: dict | None = None,
           preview: bool = False, room: float = math.inf) -> Layout:
    """``room``: how much taller than its mid self a near node may grow (the editor gives each node the free
    space below it, so settings and the preview never cover a neighbour; a selected node gets all it needs).

    Far and mid cards of nodes that are not broken depend only on their ports and flags, so equal ones share one
    Layout (a 50k-node graph opens with a few dozen layouts, not 50k). A Layout is never changed after this."""
    specs = (ntype or {}).get("params", {})
    kinds = node.get("socket_types", {})  # a zone's pairing socket is drawn as the zone, not as a row (N4)
    ins = [n for n in node.get("inputs", []) if kinds.get(n) != "zone"]
    outs = [n for n in node.get("outputs", []) if kinds.get(n) != "zone"]
    key = None
    if lod != "near" and not (status.get("error") or status.get("upstream_error")):
        key = (lod, "flags" in node, tuple(ins), tuple(outs), id(specs))
        hit = _LAYOUTS.get(key)
        if hit is not None and hit[0] is specs:
            return hit[1]
    lay = _layout(node, status, lod, tokens, ntype, preview, room, specs, ins, outs)
    if key is not None:
        if len(_LAYOUTS) > 4096:
            _LAYOUTS.clear()
        _LAYOUTS[key] = (specs, lay)
    return lay


_LAYOUTS: dict[tuple, tuple] = {}


def _layout(node: dict, status: dict, lod: str, tokens: dict, ntype: dict | None, preview: bool, room: float,
            specs: dict, ins: list, outs: list) -> Layout:
    w = W[lod]
    head = QRectF(0, 0, w, HEAD[lod])
    y = head.bottom()
    lay = Layout(lod, w, 0.0, head, None, row=ROW[lod], specs=specs)
    x = w - 6.0
    if "flags" in node and lod != "far":  # far: no flags, the name gets the room (Q W R still work)
        for f in ("display", "template", "bypass"):
            x -= FLAG_W
            lay.flags[f] = QRectF(x, (HEAD[lod] - FLAG_H) / 2 + 1, FLAG_W, FLAG_H)
            x -= FLAG_GAP
    if lod != "far":
        fm = QFontMetricsF(font(tokens, SIZES["story"]))
        fmb = QFontMetricsF(font(tokens, SIZES["story"], bold=True))
        parts = story_parts(node, status)
        broken = bool(status.get("error") or status.get("upstream_error"))
        most = max(STORY_LINES[lod], ERROR_LINES if broken else 0)
        lines = wrap(parts, w - 2 * PAD, fm, fmb, most) if parts and most else []
        lh = fm.height() * 1.08
        lay.story = QRectF(PAD, y + (6 if lines else 0), w - 2 * PAD, lh * len(lines))
        lay.story_lines = lines
        y = lay.story.bottom() + (2 if lines else 0)
    if lod == "near":
        fits = 3 if math.isinf(room) else max(0, min(3, int(room // SCRUB_H)))
        for k in key_params(node, ntype, limit=fits) if fits else ():
            spec = (ntype or {}).get("params", {}).get(k, {})
            r = QRectF(PAD, y + 4, w - 2 * PAD, SCRUB_H - 4)
            lay.params.append((k, spec.get("label", k), r, QRectF(r.right() - 104, r.top() + 1, 104, r.height() - 2)))
            y = r.bottom()
        if preview and room - len(lay.params) * SCRUB_H >= PREVIEW_H + 6:
            lay.preview = QRectF(PAD, y + 6, w - 2 * PAD, PREVIEW_H)
            y = lay.preview.bottom()
    rows = max(len(ins), len(outs))
    lay.io_top = y + (5 if lod != "far" else 3)
    for i, n in enumerate(ins):
        lay.inputs[n] = QPointF(0.0, lay.io_top + (i + 0.5) * lay.row)
    for i, n in enumerate(outs):
        lay.outputs[n] = QPointF(w, lay.io_top + (i + 0.5) * lay.row)
    y = lay.io_top + rows * lay.row
    lay.foot = QRectF(0, y + (6 if lod != "far" else 3), w, FOOT if lod != "far" else FOOT + 2)
    lay.h = lay.foot.bottom()
    return lay


def story_parts(node: dict, status: dict) -> list:
    """The sentence: the reason in red when broken, else what the node says at this frame."""
    err = status.get("error")
    if err:
        return [[_reason(err, node.get("id", "")), False]]
    if status.get("upstream_error"):
        return [[f"Waiting on {status['upstream_error']}, which does not cook", False]]
    return status.get("summary_parts") or node.get("summary_parts") or []


def _reason(err: str, node_id: str) -> str:
    """An error as the node says it: without the "node 'x':" its own name would repeat."""
    for pre in (f"node {node_id!r}: ", f'node "{node_id}": '):
        if err.startswith(pre):
            err = err[len(pre):]
    return err[:1].upper() + err[1:]


def card_path(lay: Layout, grow: float = 0.0) -> QPainterPath:
    g = grow
    c = CUT + g * 0.41
    path = QPainterPath()
    path.addPolygon(QPolygonF([QPointF(c - g, -g), QPointF(lay.w + g, -g), QPointF(lay.w + g, lay.h + g),
                               QPointF(-g, lay.h + g), QPointF(-g, c - g)]))
    path.closeSubpath()
    return path


# -- the node ----------------------------------------------------------------------------------------------
@dataclass
class State:
    """What changes a node's look besides its data."""

    selected: bool = False
    hover: bool = False
    flash: bool = False
    cooking: bool = False
    wire_kind: str | None = None  # a wire of this type is being drawn: matching inputs ring, others fade
    preview_image: QImage | None = None  # a QImage of the result, near level only
    preview_pending: bool = False
    scrub: dict = field(default_factory=dict)  # param -> value shown while dragged


def paint_node(p: QPainter, node: dict, status: dict, lay: Layout, tokens: dict, st: State | None = None) -> None:
    st = st or State()
    t = tokens
    fam = colour(t, f"family.{family(node)}")
    flags = node.get("flags", {})
    bypassed = bool(flags.get("bypass"))
    broken = bool(status.get("error"))
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    body = card_path(lay)
    # no drop shadow (glass tokens: no radius, no shadow): a dark keyline holds the card off the canvas instead
    p.setPen(QPen(colour(t, "nodecard.shadow"), 1.0))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(card_path(lay, 1.0))
    if node.get("subnet"):  # a subnet: a network behind the card, drawn as a second card a step back (N3)
        back = card_path(lay).translated(5, 5)
        p.fillPath(back, colour(t, "nodecard.bottom"))
        p.setPen(QPen(colour(t, "nodecard.rim"), 1))
        p.drawPath(back)
    paint_crest(p, node, lay, t, CREST_H[lay.lod])  # the type stays readable on a bypassed card
    p.setOpacity(0.55 if bypassed else 1.0)
    g = QLinearGradient(0, 0, 0, lay.h)
    g.setColorAt(0.0, colour(t, "nodecard.top"))
    g.setColorAt(min(0.38, 60.0 / max(lay.h, 1)), colour(t, "nodecard.mid"))
    g.setColorAt(1.0, colour(t, "nodecard.bottom"))
    p.fillPath(body, QBrush(g))
    # obsidian: a soft sheen across the upper part, and a glint just inside the lit edges
    sheen = QLinearGradient(0, 0, lay.w * 0.6, lay.h * 0.5)
    hi = colour(t, "nodecard.glint")
    sheen.setColorAt(0.0, hi)
    clear = QColor(hi)
    clear.setAlphaF(0.0)
    sheen.setColorAt(1.0, clear)
    p.fillPath(body, QBrush(sheen))
    # footer bed
    if lay.foot is not None:
        p.save()
        p.setClipPath(body)
        p.fillRect(lay.foot, colour(t, "nodecard.footer"))
        p.setPen(QPen(colour(t, "nodecard.rule"), 1))
        p.drawLine(QPointF(0, lay.foot.top()), QPointF(lay.w, lay.foot.top()))
        p.restore()
    # the header in its family's colour: a wash fading to the right, or a solid slab on a solver (Theo)
    slab = is_solver(node)
    p.save()
    p.setClipPath(body)
    if slab:
        sg = QLinearGradient(0, 0, 0, lay.head.bottom())
        sg.setColorAt(0.0, QColor(fam).lighter(112))
        sg.setColorAt(1.0, fam)
        p.fillRect(lay.head, QBrush(sg))
    else:
        wash = QLinearGradient(0, 0, lay.w, 0)
        a, b = QColor(fam), QColor(fam)
        a.setAlphaF(0.22)
        b.setAlphaF(0.04)
        wash.setColorAt(0.0, a)
        wash.setColorAt(0.85, b)
        p.fillRect(lay.head, QBrush(wash))
    p.restore()
    if lay.lod != "far":
        line = QColor(fam) if not slab else colour(t, "nodecard.shadow")
        line.setAlphaF(0.45 if not slab else 0.9)
        p.setPen(QPen(line, 1))
        p.drawLine(QPointF(0, lay.head.bottom()), QPointF(lay.w, lay.head.bottom()))
    # rim: dim all round, lit along the top and the left (and the cut)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(colour(t, "nodecard.rim"), 1))
    p.drawPath(body)
    p.setPen(QPen(colour(t, "nodecard.rim.lit"), 1))
    p.drawPolyline(QPolygonF([QPointF(0.5, lay.h - 0.5), QPointF(0.5, CUT), QPointF(CUT, 0.5),
                              QPointF(lay.w - 0.5, 0.5)]))
    glint = colour(t, "nodecard.glint")
    glint.setAlphaF(min(1.0, glint.alphaF() * 2.2))
    p.setPen(QPen(glint, 1))
    p.drawPolyline(QPolygonF([QPointF(1.5, lay.h * 0.6), QPointF(1.5, CUT + 0.6), QPointF(CUT + 0.6, 1.5),
                              QPointF(lay.w * 0.7, 1.5)]))
    # the family stripe down the left side, with a soft glow (Rafe); the crest, the medallion and the stripe
    # all carry the family, so colour never carries it alone
    edge = QPainterPath()
    edge.addPolygon(QPolygonF([QPointF(0, CUT), QPointF(STRIPE, CUT - STRIPE), QPointF(STRIPE, lay.h),
                               QPointF(0, lay.h)]))
    edge.closeSubpath()
    halo = QColor(fam)
    halo.setAlphaF(0.22)
    p.setPen(QPen(halo, 5.0))
    p.drawLine(QPointF(-1.0, CUT + 2), QPointF(-1.0, lay.h - 1))
    sg = QLinearGradient(0, 0, 0, lay.h)
    sg.setColorAt(0.0, fam)
    dim = QColor(fam).darker(190)
    sg.setColorAt(1.0, dim)
    p.fillPath(edge, QBrush(sg))
    _paint_header(p, node, status, lay, t, fam, show_off=st.hover or st.selected, slab=slab)
    if lay.story_lines:
        _paint_story(p, lay, t, error=broken or bool(status.get("upstream_error")), bypassed=bypassed)
    for name, label, r, fr in lay.params:
        _paint_param(p, node, name, label, r, fr, t, st, lay.specs.get(name, {}))
    if lay.preview is not None:
        _paint_preview(p, lay.preview, t, st)
    _paint_io(p, node, lay, t, st)
    _paint_footer(p, node, status, lay, t, st)
    p.setOpacity(1.0)
    if st.cooking:  # live: cyan (Gamma), drawn just outside the rim
        p.setPen(QPen(colour(t, "nodecard.signal"), 1.5))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(card_path(lay, 1.5))
    if broken:
        p.setPen(QPen(colour(t, "nodecard.error"), 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(card_path(lay, 0.0))
    if st.selected:
        p.setPen(QPen(colour(t, "nodecard.select"), 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(card_path(lay, 3.0))
    if st.flash:
        p.setPen(QPen(colour(t, "nodecard.flag.mark"), 3))
        p.drawPath(card_path(lay, 6.0))
    p.restore()


def paint_overview(p: QPainter, node: dict, status: dict, lay: Layout, tokens: dict, st: State | None = None) -> None:
    """A card seen from far out (under 40 % zoom): a block of its family's colour with the family's medallion
    cut out of it and its crest on top, no words (they would be 4 px), so families read by colour and by
    shape. Broken, selected, flashing and cooking still show, drawn thick enough to see at that zoom."""
    st = st or State()
    t = tokens
    fam = colour(t, f"family.{family(node)}")
    body = card_path(lay)
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    if node.get("flags", {}).get("bypass"):
        p.setOpacity(0.55)
    paint_crest(p, node, lay, t, 9.0, glow=False)
    g = QLinearGradient(0, 0, 0, lay.h)
    g.setColorAt(0.0, QColor(fam).lighter(108))
    g.setColorAt(1.0, QColor(fam).darker(135))
    p.fillPath(body, QBrush(g))
    p.save()
    p.setClipPath(body)
    if node.get("flags", {}).get("display"):  # the node the shot shows: a dark block at the right end
        p.fillRect(QRectF(lay.w - 26, 0, 26, lay.h), colour(t, "nodecard.flag.on"))
    if st.cooking:
        p.fillRect(QRectF(0, lay.h - 10, lay.w, 10), colour(t, "nodecard.signal"))
    p.restore()
    d = min(lay.h * 0.62, 40.0)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(colour(t, "nodecard.medal.cut"))
    p.drawPath(medal_path(MEDAL[family(node)], QPointF(lay.w * 0.3, lay.h / 2), d))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(colour(t, "nodecard.shadow"), 2))
    p.drawPath(body)
    p.setOpacity(1.0)
    if status.get("error"):
        p.setPen(QPen(colour(t, "nodecard.error"), 6))
        p.drawPath(card_path(lay, 0.0))
    if st.selected:
        p.setPen(QPen(colour(t, "nodecard.select"), 6))
        p.drawPath(card_path(lay, 5.0))  # inside the item's bounds (10 units above the card)
    if st.flash:
        p.setPen(QPen(colour(t, "nodecard.flag.mark"), 8))
        p.drawPath(card_path(lay, 5.0))
    p.restore()


@dataclass
class Header:
    """Where the header's words and badges go."""

    title: QRectF
    title_text: str
    type_rect: QRectF | None = None
    type_text: str = ""
    version: QRectF | None = None
    clock: QPointF | None = None


def header(node: dict, status: dict, lay: Layout, t: dict) -> Header:
    """The header's layout: title (elided before the badges, type and flags), type in grey when it fits."""
    h = lay.head
    x0 = STRIPE + 6 + MEDAL_D + 8
    right = min((r.left() for r in lay.flags.values()), default=lay.w - 6) - 6
    version = clock = None
    if node.get("version", 1) < node.get("latest_version", 1):
        txt = f"v{node.get('version', 1)} › v{node.get('latest_version', 1)}"
        bw = QFontMetricsF(font(t, SIZES["type"], mono=True)).horizontalAdvance(txt) + 8
        version = QRectF(right - bw, h.center().y() - 8, bw, 16)
        right = version.left() - 6
    if status.get("time_dependent"):
        clock = QPointF(right - 6, h.center().y() + 1)
        right -= 16
    fm = QFontMetricsF(font(t, SIZES["far.title" if lay.lod == "far" else "title"], bold=True))
    w = max(0.0, right - x0)
    title = fm.elidedText(node.get("title", ""), Qt.TextElideMode.ElideRight, w)
    if lay.lod == "far":
        return Header(QRectF(x0, h.top(), w, h.height()), title, None, "", version, clock)
    # mid and near: the name on top, under it the type (or the family when the name is the type) in caps
    type_txt = node.get("type_label") or ""
    if not type_txt or type_txt == node.get("title"):
        type_txt = FAMILY_WORD[family(node)]
    ym = QFontMetricsF(font(t, SIZES["type"], bold=True))
    top = QRectF(x0, h.top() + 3, w, h.height() * 0.55)
    sub = QRectF(x0, top.bottom() - 2, w, h.bottom() - top.bottom())
    return Header(top, title, sub, ym.elidedText(type_txt.upper(), Qt.TextElideMode.ElideRight, w), version, clock)


def _paint_header(p: QPainter, node: dict, status: dict, lay: Layout, t: dict, fam: QColor,
                  show_off: bool = True, slab: bool = False) -> None:
    """show_off: draw the B T D flags that are off too (hover or selected); at rest only the flags that are on
    show, as small latched squares (glass-look judges: chip-like B T D read as a flow builder)."""
    h = lay.head
    paint_medal(p, node, QPointF(STRIPE + 6 + MEDAL_D / 2, h.center().y()), t, MEDAL_D * (0.85 if lay.lod == "far" else 1.0),
                slab=slab)
    hd = header(node, status, lay, t)
    if hd.version is not None:
        p.setFont(font(t, SIZES["type"], mono=True))
        p.setPen(QPen(colour(t, "nodecard.warning"), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(hd.version)
        p.drawText(hd.version, Qt.AlignmentFlag.AlignCenter, f"v{node.get('version', 1)} › v{node.get('latest_version', 1)}")
    if hd.clock is not None:  # changes over time
        c = hd.clock
        p.setPen(QPen(colour(t, "nodecard.cooking"), 1.5))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(c, 5.5, 5.5)
        p.drawLine(c, c + QPointF(0, -3.5))
        p.drawLine(c, c + QPointF(2.6, 1.2))
    if hd.type_rect is not None:
        f = font(t, SIZES["type"], bold=True)
        f.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 112)
        p.setFont(f)
        tc = colour(t, "nodecard.slab.sub") if slab else QColor(fam).lighter(118)
        p.setPen(tc)
        p.drawText(hd.type_rect, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft, hd.type_text)
    p.setFont(font(t, SIZES["far.title" if lay.lod == "far" else "title"], bold=True))
    p.setPen(colour(t, "nodecard.slab.ink" if slab else "nodecard.value"))
    p.drawText(hd.title, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, hd.title_text)
    flags = node.get("flags", {})
    ff = font(t, SIZES["flag"], bold=True)
    for f, r in lay.flags.items():
        on = bool(flags.get(f))
        if not on and not show_off:
            continue
        if on:
            p.fillRect(r, colour(t, "nodecard.flag.bypass" if f == "bypass" else "nodecard.flag.on"))
            p.fillRect(QRectF(r.left() + 1.5, r.top() + 1.5, 4, 4), colour(t, "nodecard.flag.mark"))
        p.setPen(QPen(colour(t, "nodecard.flag.edge"), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(r.adjusted(0.5, 0.5, -0.5, -0.5))
        p.setFont(ff)
        p.setPen(colour(t, "nodecard.value" if on else "nodecard.flag.off"))
        p.drawText(r, Qt.AlignmentFlag.AlignCenter, {"bypass": "B", "template": "T", "display": "D"}[f])


def _paint_story(p: QPainter, lay: Layout, t: dict, error: bool, bypassed: bool) -> None:
    f, fb = font(t, SIZES["story"]), font(t, SIZES["story"], bold=True)
    fm, fmb = QFontMetricsF(f), QFontMetricsF(fb)
    lh = fm.height() * 1.08
    plain = colour(t, "nodecard.error" if error else "nodecard.tertiary" if bypassed else "nodecard.key")
    strong = colour(t, "nodecard.error" if error else "nodecard.value")
    assert lay.story is not None  # only called when the level shows the sentence
    y = lay.story.top()
    for line in lay.story_lines:
        x = lay.story.left()
        for text, bold in line:
            p.setFont(fb if bold else f)
            p.setPen(strong if bold else plain)
            p.drawText(QPointF(x, y + fm.ascent()), text)
            x += (fmb if bold else fm).horizontalAdvance(text)
        y += lh


def param_text(v: float, spec: dict) -> str:
    if spec.get("integer"):
        return f"{int(round(v))}"
    d = max(0, min(int(spec.get("decimals", 3)), 3))
    return f"{v:.{d}f}"


def _paint_param(p: QPainter, node: dict, name: str, label: str, r: QRectF, fr: QRectF, t: dict, st: State,
                 spec: dict) -> None:
    p.setFont(font(t, SIZES["param"]))
    p.setPen(colour(t, "nodecard.key"))
    p.drawText(QRectF(r.left(), r.top(), fr.left() - r.left() - 6, r.height()), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
               QFontMetricsF(p.font()).elidedText(label, Qt.TextElideMode.ElideRight, fr.left() - r.left() - 6))
    p.fillRect(fr, colour(t, "nodecard.field.bed"))
    v = float(st.scrub.get(name, node.get("params", {}).get(name, 0.0)))
    lo, hi = spec.get("soft_min"), spec.get("soft_max")
    if lo is not None and hi is not None and hi > lo:
        k = min(1.0, max(0.0, (v - lo) / (hi - lo)))
        p.fillRect(QRectF(fr.left(), fr.top(), fr.width() * k, fr.height()), colour(t, "nodecard.field.fill"))
    p.setPen(QPen(colour(t, "nodecard.field.edge"), 1))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRect(fr.adjusted(0.5, 0.5, -0.5, -0.5))
    p.setFont(font(t, SIZES["field"], mono=True))
    p.setPen(colour(t, "nodecard.value"))
    p.drawText(fr, Qt.AlignmentFlag.AlignCenter, param_text(v, spec))


def _paint_preview(p: QPainter, r: QRectF, t: dict, st: State) -> None:
    p.fillRect(r, colour(t, "nodecard.preview"))
    img = st.preview_image
    if img is not None:
        p.drawImage(r, img)
    else:
        p.setFont(font(t, SIZES["foot"]))
        p.setPen(colour(t, "nodecard.tertiary"))
        p.drawText(r, Qt.AlignmentFlag.AlignCenter, "drawing…" if st.preview_pending else "no preview")
    p.setPen(QPen(colour(t, "nodecard.rule").lighter(250), 1))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRect(r.adjusted(0.5, 0.5, -0.5, -0.5))


def _paint_io(p: QPainter, node: dict, lay: Layout, t: dict, st: State) -> None:
    kinds = node.get("socket_types", {})
    p.setFont(font(t, SIZES["io"]))
    for is_in, socks in ((True, lay.inputs), (False, lay.outputs)):
        for n, c in socks.items():
            kind = kinds.get(n, "objects")
            fade = ring = False
            if is_in and st.wire_kind is not None:
                ring, fade = kind == st.wire_kind, kind != st.wire_kind
            paint_socket(p, kind, c, t, faded=fade, ring=ring)
            if lay.lod == "far":
                continue
            p.setPen(colour(t, "nodecard.tertiary"))
            r = QRectF(PAD + 2, c.y() - lay.row / 2, lay.w - 2 * PAD - 4, lay.row)
            text = node.get("socket_labels", {}).get(n, n)  # a subnet's sockets name the inner socket (N3)
            p.drawText(r, Qt.AlignmentFlag.AlignVCenter | (Qt.AlignmentFlag.AlignLeft if is_in else Qt.AlignmentFlag.AlignRight),
                       QFontMetricsF(p.font()).elidedText(text, Qt.TextElideMode.ElideMiddle, r.width() * 0.62))


def _paint_footer(p: QPainter, node: dict, status: dict, lay: Layout, t: dict, st: State) -> None:
    assert lay.foot is not None  # every level has a footer
    r = lay.foot.adjusted(PAD, 0, -PAD, 0)
    far = lay.lod == "far"
    num_f = font(t, SIZES["far.foot" if far else "foot"], mono=True)
    unit_f = font(t, SIZES["far.foot" if far else "foot"])
    nm, um = QFontMetricsF(num_f), QFontMetricsF(unit_f)
    x = r.left()
    base = r.center().y() + nm.ascent() / 2 - 1
    broken = bool(status.get("error") or status.get("upstream_error"))
    counts = [] if broken else main_counts(status, node)
    for k, v in counts[:1] if far else counts:
        p.setFont(num_f)
        p.setPen(colour(t, "nodecard.signal" if st.cooking else "nodecard.value"))  # cyan only while it cooks
        s = short_count(v)
        p.drawText(QPointF(x, base), s)
        x += nm.horizontalAdvance(s) + 4
        p.setFont(unit_f)
        p.setPen(colour(t, "nodecard.tertiary"))
        u = unit_word(k, v)
        p.drawText(QPointF(x, base), u)
        x += um.horizontalAdvance(u) + 10
    # right: the lamp and the time
    right = r.right()
    if broken:
        p.setFont(unit_f)
        p.setPen(colour(t, "nodecard.error"))
        word = "broken" if status.get("error") else "waiting"
        ww = um.horizontalAdvance(word)
        lamp = QRectF(right - 7, r.center().y() - 3.5, 7, 7)
        p.fillRect(lamp, colour(t, "nodecard.error"))
        p.drawText(QPointF(lamp.left() - 6 - ww, base), word)
        return
    ms = status.get("cook_ms")
    cooking = st.cooking
    text = "cooking…" if cooking else (_ms(ms) if ms is not None and not far else "")
    p.setFont(num_f if not cooking else unit_f)
    tw = QFontMetricsF(p.font()).horizontalAdvance(text)
    if text:
        p.setPen(colour(t, "nodecard.key" if not cooking else "nodecard.signal"))
        p.drawText(QPointF(right - tw, base), text)
    lamp = QRectF(right - tw - (6 if text else 0) - 7, r.center().y() - 3.5, 7, 7)
    kept = status.get("kept")
    if cooking:
        p.fillRect(lamp, colour(t, "nodecard.signal"))
    elif kept == "memory":
        p.fillRect(lamp, colour(t, "nodecard.ok"))
    elif kept == "disk":
        p.setPen(QPen(colour(t, "nodecard.ok"), 1.5))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(lamp.adjusted(0.75, 0.75, -0.75, -0.75))


def _ms(ms: float) -> str:
    if ms < 0.1:
        return "<0.1 ms"
    if ms >= 1000:
        return f"{ms / 1000:.1f} s"
    if ms >= 100:
        return f"{ms:.0f} ms"
    return f"{ms:.1f} ms"


# -- wires -------------------------------------------------------------------------------------------------
def paint_wire(p: QPainter, path: QPainterPath, kind: str, tokens: dict, *, count: int | None = None,
               faint: bool = False, selected: bool = False, live: bool = False, overview: bool = False) -> None:
    """A wire: neutral grey at rest, signal cyan only while data flows down it (live: its target cooks), white
    when selected. Its width says how much it carries; coupling is dashed (Gamma reskin, glass-look judges).
    ``overview`` (zoomed far out): no dark edge under it, which would be under a pixel wide there."""
    if selected:
        col = colour(tokens, "nodecard.value")
    elif live:
        col = colour(tokens, "wire.live")
    else:
        col = colour(tokens, "wire.idle")
    w = wire_width(count)
    if faint and not selected:
        col.setAlphaF(0.35)
        w = 1.4
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    under = QColor(0, 0, 0, 110 if faint else 150)
    p.setPen(QPen(under, w + 2.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    p.setBrush(Qt.BrushStyle.NoBrush)
    if kind != "coupling" and not overview:
        p.drawPath(path)
    pen = QPen(col, w if kind != "coupling" else 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    if kind == "coupling":
        pen.setStyle(Qt.PenStyle.CustomDashLine)
        pen.setDashPattern([2.5, 2.5])
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
    p.setPen(pen)
    p.drawPath(path)


def paint_pill(p: QPainter, at: QPointF, count: int, unit: str, tokens: dict) -> QRectF:
    nf, uf = font(tokens, SIZES["pill"], mono=True), font(tokens, SIZES["pill"])
    nm, um = QFontMetricsF(nf), QFontMetricsF(uf)
    n, u = short_count(count), unit_word(unit, count)
    w = nm.horizontalAdvance(n) + 4 + um.horizontalAdvance(u) + 12
    r = QRectF(at.x() - w / 2, at.y() - 9, w, 18)
    # plain words on the wire, no pill (glass-look judges): a dark halo under the glyphs keeps them legible
    base = r.center().y() + nm.ascent() / 2 - 1
    halo = QPen(colour(tokens, "wire.halo"), 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin)
    for f, x, txt, key in ((nf, r.left() + 6, n, "nodecard.value"),
                           (uf, r.left() + 6 + nm.horizontalAdvance(n) + 4, u, "nodecard.key")):
        glyphs = QPainterPath()
        glyphs.addText(QPointF(x, base), f, txt)
        p.strokePath(glyphs, halo)
        p.fillPath(glyphs, colour(tokens, key))
    return r


def wire_path(a: QPointF, b: QPointF, style: str = "curved") -> QPainterPath:
    path = QPainterPath(a)
    if style == "straight":
        path.lineTo(b)
        return path
    if style == "angled":
        if b.x() > a.x() + 24:
            mx = (a.x() + b.x()) * 0.5
            pts = [(mx, a.y()), (mx, b.y())]
        else:
            my = (a.y() + b.y()) * 0.5
            pts = [(a.x() + 12, a.y()), (a.x() + 12, my), (b.x() - 12, my), (b.x() - 12, b.y())]
        for x, y in pts:
            path.lineTo(x, y)
        path.lineTo(b)
        return path
    dx = max(40.0, abs(b.x() - a.x()) * 0.5)
    path.cubicTo(a + QPointF(dx, 0), b - QPointF(dx, 0), b)
    return path


# -- previews ----------------------------------------------------------------------------------------------
def preview_image(geo, w: int, h: int, scale: float = 1.0):
    """A small front view (X right, Z up) of a Geometry: faces shaded by how they face the light, or points.
    Plain QImage painting, so it runs on a worker thread. None when there is nothing to draw."""
    import numpy as np
    from PySide6.QtGui import QImage

    P = np.asarray(geo.P, dtype=np.float64)
    if not len(P):
        return None
    polys = None  # faces as point-index lists, when not the geometry's own prims
    nprim = geo.count("prim")
    if not nprim and len(P) <= 2000 and geo.has_attrib("point", "scale") \
            and np.asarray(geo.attrib("point", "scale")).shape == (len(P), 3):
        # objects (an objects wire as points): draw each as its box, so a wall reads as a wall
        half = np.asarray(geo.attrib("point", "scale"), dtype=np.float64).reshape(-1, 3)
        corner = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)
        P = (P[:, None, :] + corner[None] * half[:, None, :]).reshape(-1, 3)
        quads = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
        polys = [quads[f] + 8 * i for i in range(len(half)) for f in range(6)]
    iw, ih = max(1, int(w * scale)), max(1, int(h * scale))
    img = QImage(iw, ih, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(QColor(NODE_TOKENS["nodecard.preview"]))
    # a three-quarter view from the front left and a little above, so flat grids and walls both read
    yaw, pitch = math.radians(-30.0), math.radians(25.0)
    c = P - (P.min(0) + P.max(0)) / 2
    x1 = c[:, 0] * math.cos(yaw) - c[:, 1] * math.sin(yaw)
    y1 = c[:, 0] * math.sin(yaw) + c[:, 1] * math.cos(yaw)
    u = x1
    v = c[:, 2] * math.cos(pitch) + y1 * math.sin(pitch)
    depth_of = y1 * math.cos(pitch) - c[:, 2] * math.sin(pitch)
    su, sv = float(np.ptp(u)), float(np.ptp(v))
    m = 6 * scale
    k = min((iw - 2 * m) / su if su > 1e-9 else 1e9, (ih - 2 * m) / sv if sv > 1e-9 else 1e9)
    if not math.isfinite(k) or k >= 1e9:
        k = 1.0
    sx = iw / 2 + (u - (u.min() + u.max()) / 2) * k
    sy = ih / 2 - (v - (v.min() + v.max()) / 2) * k
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    if polys is None and nprim:
        starts = np.asarray(geo.prim_start)
        vp = np.asarray(geo.vertex_point)
        idx = np.arange(nprim)
        if nprim > 6000:  # a sample is enough for a thumbnail
            idx = np.linspace(0, nprim - 1, 6000).astype(int)
        polys = [vp[starts[i]:starts[i + 1]] for i in idx]
    if polys:
        depth = []
        for i, pts in enumerate(polys):
            if len(pts) >= 2:
                depth.append((float(depth_of[pts].mean()), i, pts))
        depth.sort(key=lambda d: -d[0])  # far (larger Y) first
        light = np.array([-0.4, -0.6, 0.7])
        light /= np.linalg.norm(light)
        for _, i, pts in depth:
            q = P[pts]
            if len(q) >= 3:
                n = np.cross(q[1] - q[0], q[2] - q[0])
                ln = np.linalg.norm(n)
                lum = 0.35 + 0.55 * abs(float(n @ light) / ln) if ln > 0 else 0.5
                c = QColor.fromHslF(205 / 360, 0.14, min(0.85, lum))
                p.setPen(QPen(QColor(NODE_TOKENS["nodecard.preview"]), 0.6 * scale))
                p.setBrush(c)
                p.drawPolygon(QPolygonF([QPointF(sx[j], sy[j]) for j in pts]))
            else:
                p.setPen(QPen(QColor(NODE_TOKENS["wire.geometry"]), 1.2 * scale))
                p.drawPolyline(QPolygonF([QPointF(sx[j], sy[j]) for j in pts]))
    else:
        sel = np.arange(len(P)) if len(P) <= 4000 else np.linspace(0, len(P) - 1, 4000).astype(int)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(NODE_TOKENS["wire.geometry"]))
        r = 1.6 * scale
        for j in sel:
            p.drawEllipse(QPointF(sx[j], sy[j]), r, r)
    p.end()
    img.setDevicePixelRatio(scale)
    return img


# -- the info card (hold I) ----------------------------------------------------------------------------------
CARD_W = 300.0


def info_rows(info: dict) -> list[tuple]:
    """The card as rows: ("head", text) section titles and ("row", key, value, value is live) lines."""
    rows: list[tuple] = [("head", f"RESULT AT FRAME {info.get('frame', 0):g}")]
    if info.get("error"):
        rows.append(("error", str(info["error"])))
    for out, c in (info.get("counts") or {}).items():
        for k, v in c.items():
            rows.append(("row", f"{k.capitalize()} ({out})" if len(info.get("counts") or {}) > 1 else k.capitalize(),
                         f"{int(v):,}".replace(",", " "), True))
    size = info.get("size")
    if size:
        rows.append(("row", "Size", " × ".join(f"{x:.3g}" for x in size) + " m", False))
    attrs = info.get("attributes") or []
    if attrs:
        rows.append(("head", "ATTRIBUTES"))
        for a in attrs[:8]:
            rng = a.get("range")
            val = f"{rng[0]:.3g} … {rng[1]:.3g}" if rng else "text"
            rows.append(("row", f"{a['name']}  {a['class']} · {a['type']}", val, False))
    groups = info.get("groups") or {}
    if groups:
        items = groups.items() if isinstance(groups, dict) else ((g.get("name", "?"), g.get("size", "")) for g in groups)
        names = [f"{k} ({v})" if v != "" else str(k) for k, v in list(items)[:4]]
        rows.append(("row", "Groups", ", ".join(names), False))
    rows.append(("head", "COOK"))
    ms = info.get("cook_ms")
    share = info.get("share")
    if ms is not None:
        rows.append(("row", "Time", _ms(ms) + (f" · {share * 100:.0f}% of graph" if share is not None else ""), False))
    if info.get("why"):
        rows.append(("row", "Why it cooked", info["why"], False))
    kept = {"memory": "in memory", "disk": "on disk"}.get(info.get("kept") or "", "not kept")
    rows.append(("row", "Kept", kept, False))
    return rows


def paint_info_card(p: QPainter, at: QPointF, node: dict, info: dict, tokens: dict, bounds: QRectF | None = None
                    ) -> QRectF:
    """Draw the card with its top left at ``at`` (kept inside ``bounds``). Returns where it went."""
    t = tokens
    rows = info_rows(info)
    kf, vf, hf = font(t, 13), font(t, 13, mono=True), font(t, 12)
    km, vm = QFontMetricsF(kf), QFontMetricsF(vf)
    lh = max(km.height(), vm.height()) + 4
    inner = CARD_W - 2 * 12
    lines: list[tuple] = []
    for r in rows:  # a long value goes under its key
        if r[0] == "row" and km.horizontalAdvance(r[1]) + vm.horizontalAdvance(r[2]) + 12 > inner:
            lines.append(("row", r[1], "", r[3]))
            lines.append(("row", "", vm.elidedText(r[2], Qt.TextElideMode.ElideRight, inner), r[3]))
        else:
            lines.append(r)
    def tall(ls):
        return 12 + 26 + sum(lh + (6 if r[0] == "head" else 0) for r in ls) + 10

    if bounds is not None and tall(lines) > bounds.height() - 8:  # a short view (the drawer): fewer attributes
        heads = [i for i, r in enumerate(lines) if r[0] == "head"]
        at_attr = next((i for i in heads if lines[i][1] == "ATTRIBUTES"), None)
        if at_attr is not None:
            end = next((i for i in heads if i > at_attr), len(lines))
            attrs = lines[at_attr + 1:end]
            keep = list(attrs)
            while keep and tall(lines[:at_attr + 1] + keep + [("row", "", "", False)] + lines[end:]) > bounds.height() - 8:
                keep.pop()
            if len(keep) < len(attrs):
                more = ("row", f"+{len(attrs) - len(keep)} more", "", False)
                lines = lines[:at_attr + 1] + keep + [more] + lines[end:]
    h = tall(lines)
    box = QRectF(at.x(), at.y(), CARD_W, h)
    if bounds is not None:
        box.moveLeft(max(bounds.left() + 4, min(box.left(), bounds.right() - box.width() - 4)))
        box.moveTop(max(bounds.top() + 4, min(box.top(), bounds.bottom() - box.height() - 4)))
    lay = Layout("mid", box.width(), box.height(), QRectF(), None)
    p.save()
    p.translate(box.topLeft())
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    body = card_path(lay)
    for i, a in ((10, 0.12), (5, 0.18)):
        sh = colour(t, "nodecard.shadow")
        sh.setAlphaF(a)
        p.fillPath(card_path(lay, i * 0.6).translated(0, i * 0.8), sh)
    bg = colour(t, "nodecard.bottom")
    bg.setAlphaF(1.0)  # solid: graph text must not show through the card
    p.fillPath(body, bg)
    p.setPen(QPen(colour(t, "nodecard.rim.lit"), 1))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(body)
    paint_icon(p, icon_name(node), QPointF(12, 12), colour(t, f"family.{family(node)}"))
    p.setFont(font(t, 16, bold=True))
    p.setPen(colour(t, "nodecard.value"))
    p.drawText(QRectF(36, 8, inner - 110, 24), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
               QFontMetricsF(p.font()).elidedText(node.get("title", ""), Qt.TextElideMode.ElideRight, inner - 110))
    p.setFont(hf)
    p.setPen(colour(t, "nodecard.tertiary"))
    p.drawText(QRectF(12, 8, inner, 24), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, "INFO · hold I")
    y = 12 + 26
    for r in lines:
        if r[0] == "head":
            y += 6
            f = QFont(hf)
            f.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 114)
            p.setFont(f)
            p.setPen(colour(t, "nodecard.tertiary"))
            p.drawText(QRectF(12, y, inner, lh), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, r[1])
        elif r[0] == "error":
            p.setFont(kf)
            p.setPen(colour(t, "nodecard.error"))
            p.drawText(QRectF(12, y, inner, lh), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, km.elidedText(r[1], Qt.TextElideMode.ElideRight, inner))
        else:
            p.setFont(kf)
            p.setPen(colour(t, "nodecard.key"))
            p.drawText(QRectF(12, y, inner, lh), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, r[1])
            p.setFont(vf)
            p.setPen(colour(t, "nodecard.signal" if r[3] else "nodecard.value"))
            p.drawText(QRectF(12, y, inner, lh), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, r[2])
        y += lh
    p.restore()
    return box
