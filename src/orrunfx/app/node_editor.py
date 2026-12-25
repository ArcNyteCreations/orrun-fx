# SPDX-License-Identifier: GPL-3.0-or-later
"""Node editor for the procedural graph (see core/nodegraph.py).

Nodes tell their story (node networks N1, the look in render/node_look.py): a sentence from their own settings,
what came out (counts), cook time and cache lamp, at three zoom levels (far, mid, near). Near nodes have up to
three settings to scrub and a preview (P); hold I for a node's info card.

Networks (N3, core/nets.py): the view shows one level of the one graph. A subnet is one node there; Enter dives
into it (or into an asset, read only until E edits it in place), U goes back up, and the path bar on top says
where you are. F1 over a node opens its help card. In the Graph's full view the shot sits in an inset that
follows the display flag (app/node_nets.py draws the bar, the card and the inset).

The editor only draws what ``describe_graph`` and ``get_node_status`` return and reports what the user did (wire
drawn, wire or node deleted, node moved, node asked for, setting scrubbed); the window turns those into
commands, so an agent can do everything the editor can.
"""

from __future__ import annotations

import functools
import gc
import itertools
import math
from collections import OrderedDict
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor

from PySide6.QtCore import QEvent, QPointF, QRectF, QSizeF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFontMetricsF,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QTransform,
)
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsScene,
    QGraphicsView,
    QLineEdit,
    QMenu,
)

from ..core import nets as N
from ..render import node_look as L
from . import node_nets as NN
from . import node_decor as D
from . import node_zones as NZ
from ..core import zones as Z
from .theme import TOKENS, TOKENS_VERSION
from .ui_results import UiResults

NODE_W = L.W["mid"]  # the default (mid) width; far nodes are narrower, near ones the same
SOCKET_R = L.SOCKET / 2
# socket and wire colours by data type
SOCKET_COLOUR = {k: TOKENS.get(f"wire.{k}", L.NODE_TOKENS[f"wire.{k}"])
                 for k in ("objects", "solver", "coupling", "geometry", "field", "terrain", "terrain_feature",
                           "terrain_focus",
                           "layers", "mask", "texture", "value", "shader", "text", "bundle", "plant", "climate", "own_map", "scatter_rule", "camera", "skin")}
WIRE_HELP = {"objects": "objects", "solver": "a solver's result", "coupling": "a coupling",
             "geometry": "geometry (points, faces and attributes)",
             "field": "a field (an exact solid shape, meshed by Field to Mesh)",
             "terrain": "a terrain (a world, its erosion and its stages)",
             "terrain_feature": "a terrain feature (a shape, spline or mask that steers a terrain)",
             "terrain_focus": "where a terrain's ground is finest (the camera's way)",
             "layers": "paint layers, bottom first", "mask": "a mask (where a paint layer shows)",
             "texture": "a texture (a value or colour for every point of the surface)",
             "value": "a value (a number, vector, colour, rotation or matrix, worked out where it is used)",
             "shader": "a look (how a surface answers light)",
             "camera": "a camera (its lens, focus, rig, operator and shake so far)",
             "skin": "a skin (its tone, marks, eyes and surface so far)",
             "text": "a text (letters, a name or a file's path)",
             "bundle": "a bundle (several things under names, in one wire)",
             "plant": "a plant (what it is and how old, not grown yet)", "climate": "a climate (areas, and the time of year)",
             "own_map": "a map of your own (strong in some places, weak in others)", "scatter_rule": "a rule for where scattered things go"}
# the Add menu parts the biggest kinds of node by what they are for: the start of a type's name -> its menu
MENU = {"value": {"value_noise": "texture", "value_voronoi": "texture", "value_wave": "texture", "value_magic": "texture", "value_brick": "texture",
                  "value_checker": "texture", "value_gradient": "texture", "value_gabor": "texture", "value_white_noise": "texture",
                  "value_radial": "texture", "value_image": "texture", "value_ies": "texture", "value_mapping": "texture", "near_": "nearby",
                  "volume_": "nearby", "curve_": "nearby", "edge_": "nearby", "uv_": "nearby", "material_info": "nearby", "instance_info": "copies",
                  "scene_": "scene", "value_sound": "scene", "function_": "function", "list_": "function", "bundle_": "function"},
        "attribute": {"curve_": "curve", "edge_": "curve", "instance_": "copies", "list_": "function"},
        "geometry": {"curve_": "curve"}}


def menu_of(kind: str, category: str) -> str:
    """The Add menu a node type is in."""
    if kind == "value_wavelength":
        return "value"
    return next((m for start, m in MENU.get(category, {}).items() if kind.startswith(start)), category)


ZONE_HELP = {"foreach": "A start and an end: the nodes between run once per piece, point, primitive, object or copy",
             "repeat": "A start and an end: the nodes between run N times, each pass on the last result",
             "simulation": "A start and an end: the nodes between carry the state from frame to frame"}

FLAG_W = L.FLAG_W  # the B T D slabs in the header; the click target is the slab plus its gap, header high
FLAG_LETTER = {"bypass": "B", "template": "T", "display": "D"}
# zoom levels (node networks N1): far below 80 %, near from 130 %; a little hysteresis so a zoom does not flicker
LOD_FAR, LOD_NEAR, LOD_SLACK = 0.8, 1.3, 0.05
HEAVY_MS = 50.0  # a node whose last cook took longer shows no preview until P turns it on
SPREAD = L.SPREAD  # graph units -> editor units (render/node_look.py)


def to_view(pos) -> QPointF:
    return QPointF(float(pos[0]) * SPREAD[0], float(pos[1]) * SPREAD[1])


def to_graph(pt: QPointF) -> list[float]:
    return [round(pt.x() / SPREAD[0], 2), round(pt.y() / SPREAD[1], 2)]


SHOWN = ("geometry", "objects")  # outputs a preview can draw (fields wait on the unified field, U1)


def scrub_value(v: float, spec: dict) -> float | int:
    """A scrubbed or typed value kept inside the setting's limits (whole numbers stay whole)."""
    lo, hi = spec.get("min"), spec.get("max")
    if lo is not None:
        v = max(v, float(lo))
    if hi is not None:
        v = min(v, float(hi))
    if spec.get("integer"):
        return int(round(v))  # an integer setting refuses 5.0
    return round(v, max(int(spec.get("decimals", 3)), 0) + 2)


_TOKENS_CACHE: list = [None, None]  # (TOKENS_VERSION, merged tokens)


def _tokens() -> dict:
    """The node look's tokens with the theme's on top; read once per theme change (painting asks per card)."""
    if _TOKENS_CACHE[0] != TOKENS_VERSION[0] or _TOKENS_CACHE[1] is None:
        _TOKENS_CACHE[:] = [TOKENS_VERSION[0], {**L.NODE_TOKENS, **{k: v for k, v in TOKENS.items() if k in L.NODE_TOKENS}}]
    return _TOKENS_CACHE[1]


@contextmanager
def _no_gc():
    """No cyclic garbage collection while a graph or status update runs: comparing 50k fresh records made the
    collector walk every object several times (half the time of an edit). Collected as usual afterwards."""
    was = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was:
            gc.enable()


_SERIALS = itertools.count(1)
OVERVIEW = 0.4  # under this zoom a card is a family-coloured block with no words (they would be 4 px)
SETTLE_MS = 150  # the wheel stopped this long ago: draw the cards sharp at the new zoom
BOUNDS = Qt.ItemSelectionMode.IntersectsItemBoundingRect  # scene look-ups by bounds (shapes cost a path each)


class _CardCache:
    """Each node card's picture, drawn at the zoom it was last shown at (device pixels) and reused while panning.

    While the wheel turns (the view's ``_zooming``) a card whose picture is from another zoom draws that picture
    scaled instead of painting itself again in Python; SETTLE_MS after the last notch the view repaints and the
    cards are drawn sharp. The pictures live in one least-recently-used store with a byte limit, so panning
    across 50k nodes does not keep 50k pictures."""

    LIMIT = 96 * 2**20

    def __init__(self) -> None:
        self.pix: OrderedDict[int, tuple] = OrderedDict()  # serial -> (key, scale, QPixmap, bytes)
        self.bytes = 0

    def drop(self, item: NodeItem) -> None:
        hit = self.pix.pop(item._serial, None)
        if hit is not None:
            self.bytes -= hit[3]

    def clear(self) -> None:
        self.pix.clear()
        self.bytes = 0

    def paint(self, item: NodeItem, p: QPainter, widget=None) -> None:
        t = p.worldTransform()
        s = t.m11()
        overview = s < OVERVIEW
        if t.isRotating() or s <= 0 or abs(t.m22() - s) > 1e-9 * s:  # a sheared or mirrored view: plain paint
            item.paint_card(p, overview)
            return
        dev = p.device()
        dpr = dev.devicePixelRatioF() if dev is not None else 1.0
        key = (item._gen, overview, item.look.selected, dpr, TOKENS_VERSION[0])
        br = item.boundingRect()
        hit = self.pix.get(item._serial)
        if hit is not None and hit[0] == key:
            pix = hit[2]
            if hit[1] == s:  # panning: the picture at whole device pixels, as Qt's device cache does
                self.pix.move_to_end(item._serial)
                at = t.map(br.topLeft())
                p.save()
                p.setWorldTransform(QTransform())
                p.drawPixmap(QPointF(round(at.x() * dpr) / dpr, round(at.y() * dpr) / dpr), pix)
                p.restore()
                return
            view = widget.parentWidget() if widget is not None else None
            if getattr(view, "_zooming", False) and 0.6 < s / hit[1] < 1.7:
                # the wheel is turning: the last picture, scaled (one from much further out or in is drawn again:
                # scaling it would cost more than drawing, and look blurred)
                self.pix.move_to_end(item._serial)
                p.save()
                p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
                p.drawPixmap(br, pix, QRectF(pix.rect()))
                p.restore()
                return
        w, h = math.ceil(br.width() * s * dpr) + 1, math.ceil(br.height() * s * dpr) + 1
        if w * h > 16_000_000:  # absurdly close: no picture
            item.paint_card(p, overview)
            return
        pix = QPixmap(w, h)
        pix.setDevicePixelRatio(dpr)
        pix.fill(Qt.GlobalColor.transparent)
        q = QPainter(pix)
        q.scale(s, s)
        q.translate(-br.left(), -br.top())
        item.paint_card(q, overview)
        q.end()
        self.drop(item)
        nbytes = w * h * 4
        self.pix[item._serial] = (key, s, pix, nbytes)
        self.bytes += nbytes
        while self.bytes > self.LIMIT and len(self.pix) > 1:
            _k, old = self.pix.popitem(last=False)
            self.bytes -= old[3]
        at = t.map(br.topLeft())
        p.save()
        p.setWorldTransform(QTransform())
        p.drawPixmap(QPointF(round(at.x() * dpr) / dpr, round(at.y() * dpr) / dpr), pix)
        p.restore()


CARDS = _CardCache()


# looked up once: enum arithmetic costs microseconds a node, and a 50k graph makes 50k items
_NODE_FLAGS = (QGraphicsItem.GraphicsItemFlag.ItemIsMovable | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
               | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges)
_POS_CHANGED = QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged
_SEL_CHANGED = QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged
_WIRE_FLAGS = QGraphicsItem.GraphicsItemFlag.ItemIsSelectable


class NodeItem(QGraphicsItem):
    """One node: drawn by render/node_look.py at the view's zoom level (far, mid or near)."""

    FLAG_TIPS = {
        "display": "Display flag (R): the viewport and the spreadsheet show this node's result",
        "template": "Template flag (W): also show this node faintly, as a guide",
        "bypass": "Bypass flag (Q): pass the input through unchanged, as if this node were not there",
    }

    def __init__(self, node: dict, ntype: dict | None = None, lod: str = "mid", status: dict | None = None):
        super().__init__()
        self.box = None  # the network box holding this node (node_decor.BoxItem), if any
        self.node = node
        self.ntype = ntype or {}
        self.lod = lod
        self.status: dict = status or {}  # from get_node_status: error, counts, cook_ms, kept, summary...
        self._serial = next(_SERIALS)  # names its picture in the card cache
        self._gen = 0  # bumped by update(): the cached picture is out of date
        self.edges: list[EdgeItem] = []
        self.look = L.State()
        self.preview = False  # near level: the result's thumbnail (P)
        self.room = float("inf")  # near level: how much it may grow below (the view keeps neighbours clear)
        # placed before it asks for move notices: no itemChange calls for the first place (a 50k graph opens faster)
        self.setPos(to_view(node["pos"]))
        self.setFlags(_NODE_FLAGS)
        # the card is drawn into a picture of its own (paint, CARDS) and reused while panning, and scaled while
        # the wheel turns: Qt's device cache would draw every card again on every zoom step
        self._tip_stale = True  # the hover text is worked out when first needed (a 50k graph opens faster)
        self._tip = ""
        self.setAcceptHoverEvents(True)
        self._hover = False
        self.stale = False  # laid out for another level: done when first read (lay) or shown (refresh_visible)
        self._lay = L.layout(node, self.status, lod, _tokens(), self.ntype)
        self._br = self._bounds()
        if node.get("rail") or node.get("read_only"):  # the rails of a subnet sit where the view puts them
            self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, False)

    # -- state -----------------------------------------------------------------------------------------
    @property
    def flags(self) -> dict:
        return self.node.get("flags", {})

    @property
    def lay(self) -> L.Layout:
        """The card's layout for the level shown (a stale one is laid out now, see NodeView._fit_near)."""
        if self.stale:
            view = self._view()
            if view is not None:
                view._lay_out(self)
            else:
                self.stale = False
                self.relayout()
        return self._lay

    @lay.setter
    def lay(self, lay: L.Layout) -> None:
        self._lay = lay
        self._br = self._bounds()

    @property
    def h(self) -> float:
        return self.lay.h

    @property
    def w(self) -> float:
        return self.lay.w

    @property
    def flash(self) -> bool:
        return self.look.flash

    @flash.setter
    def flash(self, on: bool) -> None:
        self.look.flash = on
        self.update()

    @property
    def wire_kind(self) -> str | None:
        return self.look.wire_kind

    @wire_kind.setter
    def wire_kind(self, kind: str | None) -> None:
        self.look.wire_kind = kind

    def relayout(self) -> None:
        """Lay the node out again (zoom level, sentence, preview changed); wires follow its sockets."""
        lay = L.layout(self.node, self.status, self.lod, _tokens(), self.ntype, preview=self.preview, room=self.room)
        if lay is not self._lay:  # equal cards share one layout: the same one means nothing moved
            if (lay.w, lay.h) != (self._lay.w, self._lay.h):
                self.prepareGeometryChange()
                view = self._view()
                if view is not None:
                    view._bounds_grew(self)
            self._lay = lay
            self._br = self._bounds()
            for e in self.edges:
                e.update_path()
            if self.box is not None:
                self.box.refit()
        self.update()

    def update(self, *args) -> None:  # noqa: D102 - every look change comes through here: the picture is redrawn
        self._gen += 1
        super().update(*args)

    def _view(self):
        sc = self.scene()
        vs = sc.views() if sc is not None else ()
        return vs[0] if vs else None

    def set_lod(self, lod: str) -> None:
        if lod != self.lod:
            self.lod = lod
            self.relayout()

    def set_status(self, status: dict) -> None:
        self.status = status or {}
        self._tip_stale = True
        if self._hover:
            self.setToolTip(self._base_tip)
        self.relayout()

    @property
    def _base_tip(self) -> str:
        """The hover text: the node's help, after any problem and what it does now."""
        if self._tip_stale:
            self._tip_stale = False
            self._tip = self._make_tip()
        return self._tip

    def toolTip(self) -> str:  # noqa: N802 - Qt's name; the text is worked out on first use
        if self._tip_stale or not super().toolTip():
            super().setToolTip(self._base_tip)
        return super().toolTip()

    def _make_tip(self) -> str:
        tip = self.node.get("help") or self.node["title"]
        if self.node["title"] != self.node["id"]:  # what an expression or a command calls it
            tip += f"\n\nIts id: {self.node['id']}"
        if self.outdated:
            tip = (f"Version {self.node['version']} of this node; version {self.node['latest_version']} is "
                   f"available (select it and press Upgrade in Properties)\n\n{tip}")
        if self.status.get("error"):
            tip = f"⚠ {self.status['error']}\n\n{tip}"
        elif self.status.get("upstream_error"):
            tip = f"Waiting on {self.status['upstream_error']!r}, which does not cook\n\n{tip}"
        else:  # the card shows its title only: what it does now is the first line on hover (Gamma reskin)
            story = "".join(str(part[0]) for part in L.story_parts(self.node, self.status) if part)
            if story and story != tip:
                tip = f"{story}\n\n{tip}"
        if self.status.get("time_dependent"):
            tip += "\n\nChanges over time (keyframes or expressions)"
        return tip

    def title_layout(self) -> tuple[QRectF, str]:
        """Where the name goes and its text: long names end in "…" before the badges, type and flags (judges
        r12: titles ran over them); the tooltip keeps the whole name."""
        hd = L.header(self.node, self.status, self.lay, _tokens())
        return hd.title, hd.title_text

    @property
    def outdated(self) -> bool:
        return self.node.get("version", 1) < self.node.get("latest_version", 1)

    @property
    def heavy(self) -> bool:
        """Slow or simulated: no preview unless asked for (P)."""
        return (self.node.get("kind") in ("solver", "output") or bool(self.status.get("time_dependent"))
                or (self.status.get("cook_ms") or 0.0) > HEAVY_MS)

    # -- hit tests ---------------------------------------------------------------------------------------
    def flag_at(self, local: QPointF) -> str | None:
        """Which flag slab a point (item coordinates) is on: the slab and its gap, the header's full height."""
        if "flags" not in self.node or not 0 <= local.y() <= self.lay.head.bottom():
            return None
        for f, r in self.lay.flags.items():
            if r.left() - L.FLAG_GAP / 2 <= local.x() <= r.right() + L.FLAG_GAP / 2 + (6 if f == "display" else 0):
                return f
        return None

    def param_at(self, local: QPointF) -> str | None:
        """The key setting whose scrub field is under a point (near level), or None."""
        for name, _label, _row, fr in self.lay.params:
            if fr.adjusted(-2, -3, 2, 3).contains(local):
                return name
        return None

    def socket_type(self, name: str) -> str:
        return self.node.get("socket_types", {}).get(name, "objects")

    def boundingRect(self) -> QRectF:  # a stale card keeps its last size until it is shown (no layout here)
        return self._br  # Qt asks many times a frame: kept, not built per call

    def _bounds(self) -> QRectF:
        return QRectF(-L.SOCKET - 6, -10, self._lay.w + 2 * L.SOCKET + 12, self._lay.h + 26)  # sockets, rings

    def shape(self) -> QPainterPath:
        return L.card_path(self.lay, 2.0)

    def socket_pos(self, name: str, is_input: bool) -> QPointF:
        # the last layout: a wire to a stale node off screen must not lay that node out (and its wires' nodes...)
        return self.pos() + (self._lay.inputs if is_input else self._lay.outputs)[name]

    def socket_at(self, scene_pt: QPointF) -> tuple[str, bool] | None:
        for is_input, socks in ((True, self.lay.inputs), (False, self.lay.outputs)):
            for n, c in socks.items():
                if (self.pos() + c - scene_pt).manhattanLength() <= SOCKET_R * 2.4:
                    return n, is_input
        return None

    def port_row_at(self, scene_pt: QPointF, inputs: bool = True) -> tuple[str, bool] | None:
        """The port whose dot or name is under a point: the dot, or the name's own words (judges 12-13: a press
        on the "Geometry" label toggled a flag strip and no wire started). The rest of the row still grabs the
        node. ``inputs`` False looks at outputs only (a press starts wires from outputs)."""
        hit = self.socket_at(scene_pt)
        if hit and (inputs or not hit[1]):
            return hit
        local = scene_pt - self.pos()
        fm = QFontMetricsF(L.font(_tokens(), L.SIZES["io"]))
        w, row = self.lay.w, self.lay.row
        for is_input, socks in ((True, self.lay.inputs), (False, self.lay.outputs)):
            if is_input and not inputs:
                continue
            for n, c in socks.items():
                label = self.node.get("socket_labels", {}).get(n, n)
                # the words, from the dot side; never past 40% of the card, so its middle always grabs the node
                # (a mid card has no story line, and its middle is an io row; wide fonts reached it on Windows)
                words = min(fm.horizontalAdvance(label) + L.PAD + 6, w * 0.4)
                on_words = local.x() <= words if is_input else local.x() >= w - words
                if abs(local.y() - c.y()) < row / 2 and on_words and -SOCKET_R * 2 <= local.x() <= w + SOCKET_R * 2:
                    return n, is_input
        return None

    def drop_target(self, scene_pt: QPointF, kind: str) -> tuple[str | None, bool]:
        """Where a wire of ``kind`` dropped at a point lands on this node: (input, fits). An input row takes it
        if its type matches; anywhere else on the node takes the first free matching input (Houdini's habit).
        (None, False) when the point is off the node or no input takes this kind."""
        hit = self.port_row_at(scene_pt)
        if hit and hit[1]:
            return hit[0], self.socket_type(hit[0]) == kind
        if not QRectF(0, 0, self.lay.w, self.lay.h).contains(scene_pt - self.pos()):
            return None, False
        fits = [n for n in self.node["inputs"] if self.socket_type(n) == kind]
        taken = {e.edge["in"] for e in self.edges if e.b is self}
        free = [n for n in fits if n not in taken]
        return ((free or fits)[0], True) if fits else (None, False)

    # -- events ----------------------------------------------------------------------------------------
    def hoverEnterEvent(self, e):
        self._hover = True
        self.look.hover = True
        self.setToolTip(self._base_tip)
        self.update()  # the flags that are off show while the pointer is on the card

    def hoverLeaveEvent(self, e):
        self._hover = False
        self.look.hover = False
        self.update()

    def hoverMoveEvent(self, e):
        f = self.flag_at(e.pos())
        prm = self.param_at(e.pos())
        self.setCursor(Qt.CursorShape.PointingHandCursor if f else Qt.CursorShape.SizeHorCursor if prm else Qt.CursorShape.ArrowCursor)
        if f and "flags" in self.node:
            on = self.flags.get(f)
            self.setToolTip(f"{self.FLAG_TIPS[f]}. {'On' if on else 'Off'}: click to turn it {'off' if on else 'on'}")
        elif prm:
            spec = self.lay.specs.get(prm, {})
            unit = f" ({spec['unit']})" if spec.get("unit") else ""
            self.setToolTip(f"{spec.get('label', prm)}{unit}: drag to scrub (Shift fine), click to type")
        else:
            self.setToolTip(self._base_tip)

    def paint(self, p: QPainter, _option=None, widget=None):
        self.look.selected = self.isSelected()
        CARDS.paint(self, p, widget)

    def paint_card(self, p: QPainter, overview: bool) -> None:
        """The card itself, in item units: full, or a family-coloured block when zoomed far out."""
        if overview:
            L.paint_overview(p, self.node, self.status, self.lay, _tokens(), self.look)
        else:
            L.paint_node(p, self.node, self.status, self.lay, _tokens(), self.look)

    def itemChange(self, change, value):
        if change == _POS_CHANGED:
            for e in self.edges:
                e.update_path()
            if self.box is not None and not self.box._moving:
                self.box.refit()  # a box grows to hold a node dragged to its edge
            view = self._view()
            if view is not None:
                view._bounds_grew(self)
        elif change == _SEL_CHANGED:
            self.update()
        return super().itemChange(change, value)


class EdgeItem(QGraphicsPathItem):
    """A wire: its colour is the data type, its thickness the element count (log), a pill names the count on
    long wires and on hover, it fades when nothing flows, coupling is dashed, and a dot runs along it only while
    the node it feeds cooks."""

    LONG = 360.0  # wires longer than this carry their count pill

    def __init__(self, edge: dict, a: NodeItem, b: NodeItem):
        super().__init__()
        self.edge, self.a, self.b = edge, a, b
        a.edges.append(self)
        b.edges.append(self)
        self.setZValue(-1)
        self.fixed = edge.get("fixed", False)
        self.type = a.socket_type(edge["out"])
        if not self.fixed:
            self.setFlags(_WIRE_FLAGS)
        self.setAcceptHoverEvents(True)
        self.hover = False
        self.dot: float | None = None  # 0..1 along the wire while the target cooks
        self.dots: list[D.DotItem] = []  # reroute dots (node networks N2)
        self.update_path()  # the hover text is set on first hover (toolTip): a 50k graph opens faster

    def toolTip(self) -> str:
        edge = self.edge
        mode = f" ({edge['mode']} coupling)" if edge.get("mode") else ""
        return (f"{edge['from']} → {edge['to']}{mode}. Select and press X to remove; double-click to add "
                "a reroute dot")

    def shape(self):  # a wider target than the line
        from PySide6.QtGui import QPainterPathStroker

        stroker = QPainterPathStroker()
        stroker.setWidth(10)
        return stroker.createStroke(self.path())

    def boundingRect(self) -> QRectF:
        return self._br  # thick pens and the count pill (update_path keeps it)

    def ends(self) -> tuple[QPointF, QPointF]:
        """Where the wire starts and ends: the sockets, or the bar of a folded box hiding a node."""
        a = (self.a.box.port(False) if self.a.box is not None and self.a.box.folded
             else self.a.socket_pos(self.edge["out"], False))
        b = (self.b.box.port(True) if self.b.box is not None and self.b.box.folded
             else self.b.socket_pos(self.edge["in"], True))
        return a, b

    def update_path(self):
        self.prepareGeometryChange()
        try:
            a, b = self.ends()
        except KeyError:  # a node's ports changed under this wire (a subnet lost one): _update_wires drops the wire next
            self.setVisible(False)
            return
        pts = [a, *(d.pos() for d in getattr(self, "dots", ())), b]
        path = D.path_through(pts, WIRE_STYLE)
        self._br = path.boundingRect().adjusted(-70, -14, 70, 14)
        self.setPath(path)
        inside = self.a.box is not None and self.a.box is self.b.box and self.a.box.folded
        self.setVisible(not inside)
        for d in getattr(self, "dots", ()):
            d.setVisible(not inside)

    def make_dots(self) -> None:
        """The wire's reroute dots as items (graph units in the data, editor units on screen)."""
        for i, pt in enumerate(self.edge.get("via", ())):
            d = D.DotItem(self, i, to_view(pt))
            self.scene().addItem(d)
            self.dots.append(d)
        if self.dots:
            self.update_path()

    def dot_points(self) -> list[list[float]]:
        return [to_graph(d.pos()) for d in self.dots]

    def _request_dots(self, pts: list) -> None:
        view = self.scene().views()[0] if self.scene() and self.scene().views() else None
        if view is not None:
            e = self.edge
            view.request("set_wire_dots", {"source": e["from"], "output": e["out"], "target": e["to"],
                                           "input": e["in"], "dots": pts})

    def view_remove_dot(self, index: int) -> None:
        pts = self.dot_points()
        del pts[index]
        self._request_dots(pts)

    def add_dot(self, at: QPointF) -> list[list[float]]:
        """Put a dot on the wire at a point (scene units), in its place along the wire. Returns the new dots."""
        path = self.path()
        n = 200
        samples = [path.pointAtPercent(i / n) for i in range(n + 1)]

        def t_of(pt: QPointF) -> int:
            return min(range(n + 1), key=lambda i: (samples[i] - pt).manhattanLength())

        tc = t_of(at)
        pts = self.dot_points()
        index = sum(1 for d in self.dots if t_of(d.pos()) < tc)
        pts.insert(index, to_graph(at))
        self._request_dots(pts)
        return pts

    def mouseDoubleClickEvent(self, e):
        self.add_dot(e.scenePos())

    def carried(self) -> tuple[int, str] | None:
        """(count, unit) flowing along this wire, from the source node's footer counts."""
        if self.a.status.get("error") or self.a.status.get("upstream_error"):
            return None
        return L.wire_count(self.a.status, self.edge["out"])

    @property
    def faint(self) -> bool:
        got = self.carried()
        return bool(self.a.flags.get("bypass")) or (got is not None and got[0] == 0)

    def hoverEnterEvent(self, e):
        self.hover = True
        self.setToolTip(self.toolTip())
        self.update()

    def hoverLeaveEvent(self, e):
        self.hover = False
        self.update()

    def paint(self, p, option, widget=None):
        got = self.carried()
        t = _tokens()
        view = widget.parentWidget() if widget is not None else None
        # far out, or while the wheel turns: one stroke, no dark edge under it (half the cost of a wire)
        light = p.worldTransform().m11() < OVERVIEW or getattr(view, "_zooming", False)
        L.paint_wire(p, self.path(), self.type, t, count=got[0] if got else None, faint=self.faint,
                     selected=self.isSelected() or getattr(self, "hint", False), live=self.dot is not None,
                     overview=light)
        if self.dot is not None:
            at = self.path().pointAtPercent(self.dot)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(L.NODE_TOKENS["nodecard.value"]))
            p.drawEllipse(at, 4.0, 4.0)
        if got and got[0] and (self.hover or (self.path().length() > self.LONG and self.a.lod != "far")):
            L.paint_pill(p, self.path().pointAtPercent(0.5), got[0], got[1], t)


GRID = 24  # node editor dot grid, scene units
WIRE_STYLES = ("curved", "straight", "angled")
WIRE_STYLE = "curved"  # Preferences > Editing > Node Editor > Wire Style


def wire(a: QPointF, b: QPointF) -> QPainterPath:
    return L.wire_path(a, b, WIRE_STYLE)


_POOL: ThreadPoolExecutor | None = None


def _pool() -> ThreadPoolExecutor:
    """One plain Python thread draws every preview, one at a time. Not a QThreadPool: deleting a view would wait
    there for a running preview while holding the interpreter, and the preview needs it to finish."""
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="node-preview")
    return _POOL


def _draw_preview(provider, key: tuple, scale: float, deliver) -> None:
    """Draw one node's preview off the UI thread; the geometry comes from the view's preview_provider."""
    img = None
    try:
        geo = provider(key[0]) if provider is not None else None
        if geo is not None:
            img = L.preview_image(geo, int(L.W["near"] - 2 * L.PAD), int(L.PREVIEW_H), scale)
    except Exception:  # noqa: BLE001 - a preview never breaks the editor; the node says "no preview"
        img = None
    deliver(key, img)  # UiResults.post: queued to the view, dropped if the view closed while this was drawing


def _draw_inset(provider, key: tuple, scale: float, deliver) -> None:
    """The full view's shot inset: the display node's result, a bigger preview drawn the same way."""
    img = None
    try:
        geo = provider(key[1]) if provider is not None else None
        if geo is not None:
            img = L.preview_image(geo, int(NN.INSET_W - 16), int(NN.INSET_H - 36), scale)
    except Exception:  # noqa: BLE001 - the inset says "no view" instead
        img = None
    deliver(key, img)


class NodeView(QGraphicsView):
    objectSelected = Signal(object)  # object name, or None
    nodesMoved = Signal(dict)  # node id -> [x, y]
    findRequested = Signal()  # Ctrl+F: search the nodes by name
    nodeSelected = Signal(object)  # node id, or None
    linkAdded = Signal(str, str, str, str)  # source node, output, target node, input
    addRequested = Signal(str, list)  # node type, [x, y] in the graph
    flagToggled = Signal(str, str)  # node id, flag: display, bypass or template
    assetRequested = Signal(list)  # node ids to package as an asset
    unpackRequested = Signal(str)  # asset node id to unpack into its inner nodes
    paramChanged = Signal(str, str, object)  # node id, parameter, value: a scrub field on a near node
    editRequested = Signal(str, dict)  # a network edit command and its arguments (node networks N2)
    message = Signal(str)
    # node networks N3
    levelChanged = Signal(object)  # the subnet now shown (None: the top level)
    collapseRequested = Signal(list)  # node and subnet ids to put in a new subnet (Shift+C, Ctrl+G)
    unpackSubnetRequested = Signal(str)
    promoteRequested = Signal(str, str)  # subnet, "node.param" dropped on it
    editAssetRequested = Signal(str)  # asset node to open in place (E inside it)
    finishAssetRequested = Signal(str, bool)  # subnet of an asset being edited, save (else put back)
    exampleRequested = Signal(str, list)  # node type, [x, y]: its help card's example network
    fullViewRequested = Signal()  # the path bar's Drawer / Full view button

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        # the edge cues (drawForeground) sit in screen space, so a scroll repaints the whole view
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.items_by_id: dict[str, NodeItem] = {}
        self.edges: list[EdgeItem] = []
        self.zones: list[dict] = []  # zones of the shown level (app/node_zones.py)
        self._zone_hits: list = []
        self._pan = None
        self._wire = None  # (node, socket name, temp path item) while drawing a wire
        self.grid_snap = False  # Preferences > Editing > Snap Nodes to Grid
        self.node_types: dict = {}  # from describe_node_types; fills the add menu
        self._menu_pos = [0.0, 0.0]
        self._press_pos: dict[str, QPointF] = {}
        self._syncing = False
        self.user_view = False  # until the user zooms or pans, the view keeps everything framed
        self.status: dict[str, dict] = {}  # node id -> status (error, time_dependent, ...)
        self._flash: set[str] = set()  # nodes ringed for a moment (flash_node)
        # node networks N1
        self.lod = "mid"  # far, mid or near: follows the zoom
        self.lod_lock: str | None = None  # hold every node at one level whatever the zoom (set_lod_lock)
        self.drawer = False  # in a drawer: framed by itself it keeps the nodes readable and whole (_frame_drawer)
        self.info_provider = None  # node id -> engine.node_info(...) dict, for the info card (hold I)
        self.preview_provider = None  # node id -> Geometry | None; called on a worker thread
        self._info: tuple[str, dict] | None = None  # (node, info) while I is held
        self._preview_on: dict[str, bool] = {}  # P per node; unset = on unless the node is heavy
        self._previews: dict[tuple, object] = {}  # (node, content key) -> QImage
        self._preview_jobs: set[tuple] = set()
        self._previews_back = UiResults(self, name="node-previews")  # worker previews come back queued (issue 388)
        self._preview_done = functools.partial(self._previews_back.post, self._on_preview)
        self._scrub: dict | None = None  # a scrub field being dragged
        self._typing: QLineEdit | None = None
        self._cooking: set[str] = set()
        self._dot_t = 0.0
        self._dot_timer = QTimer(self)
        self._dot_timer.setInterval(33)
        self._dot_timer.timeout.connect(self._step_dots)
        self.scene().selectionChanged.connect(self._on_selection)
        # node networks N3: one level of the graph at a time
        self.current_net: str | None = None  # the subnet shown (None: the top level); N2's paste reads it
        self.asset_look: dict | None = None  # look_inside_asset() while inside an asset (read only)
        self.pending_net: str | None = None  # go into this subnet once the graph has it (an asset opened to edit)
        self.asset_provider = None  # asset node id -> engine.look_inside_asset(...)
        self.help_provider = None  # node type -> engine.node_help(...)
        self.full_view = False  # the Graph fills the stage: path bar always, the shot inset (display node)
        self._graph: dict | None = None  # the whole describe_graph, every level
        self._chain: list[str] = []  # the path down to current_net, to climb out when a subnet goes away
        self._path: list[dict] = [{"id": None, "label": "Scene"}]
        self._bar_hits: list = []  # (viewport rect, action) of the path bar
        self._help: dict | None = None  # the help card shown (F1)
        self._help_hits: list = []
        self._inset_img = None
        self._inset_key: tuple | None = None
        self.setAcceptDrops(True)
        # node networks N2
        self.clip_provider = None  # node ids -> engine.copy_nodes(...) clipboard dict
        self.boxes: dict[str, D.BoxItem] = {}
        self.notes: dict[str, D.NoteItem] = {}
        self._insert_hint: EdgeItem | None = None  # the wire a dragged node would go onto
        self._note_ids: set[str] = set()
        self._write_new_note = False  # Shift+P: open the new note for writing once it arrives
        # scale (node-editor-scale brief): nothing that runs per frame, per click or per edit walks every node
        self._edge_by_key: dict[tuple, EdgeItem] = {}  # (from, out, to, in) -> wire
        self._node_src: dict[str, dict] = {}  # id -> the record its item shows (what an edit is compared with)
        self._edge_list: list[dict] = []
        self._node_list: list[dict] = []
        self._shown_by_id: dict[str, dict] = {}
        self._order: dict[str, int] = {}  # id -> place in the graph's node list (selected_nodes keeps it)
        self._level_built: tuple | None = None  # the level the items show: an edit there updates them in place
        self._types_built: dict | None = None
        self._decor_src: tuple | None = None  # the boxes and notes the decor items were made from
        self._items_rect: QRectF | None = None  # what the nodes and decor cover (None: measure again)
        self._index_rect: QRectF | None = None  # the scene's own rect (_keep_index_rect)
        self._n_stale = 0  # how many nodes are not laid out for this level yet (NodeItem.stale)
        self._grid: tuple | None = None  # (key, tiled grid brush)
        self._model_gen = 0  # bumped by set_graph and set_status (the path bar's totals)
        self._model_gen_graph = 0
        self._bar_stats: tuple | None = None
        self._zone_nodes: dict = {}
        self._zooming = False  # the wheel turned in the last SETTLE_MS: cards draw their pictures scaled
        self._settle = QTimer(self)
        self._settle.setSingleShot(True)
        self._settle.setInterval(SETTLE_MS)
        self._settle.timeout.connect(self._zoom_settled)

    # -- model --------------------------------------------------------------------------------
    def set_graph(self, graph: dict) -> None:
        """Show ``graph`` (describe_graph). On the level already shown only what changed is touched: nodes, wires,
        boxes, notes and dots are matched by id, so an edit to one node of 50k costs about one node."""
        with _no_gc():
            self._set_graph(graph)

    def _set_graph(self, graph: dict) -> None:
        self._graph = graph
        self._model_gen += 1
        self._model_gen_graph = self._model_gen
        graph = self._shown_graph(graph)
        # a new set of node types (an asset made or loaded) makes every item again: their settings may differ
        level = (self.current_net, id(self.asset_look) if self.asset_look is not None else None, id(self.node_types))
        had_items = bool(self.items_by_id) and self.viewport().width() > 1
        shown = self.mapToScene(self.viewport().rect()).boundingRect()
        self._syncing = True
        if self.items_by_id and level == self._level_built and self._types_built is self.node_types:
            self._update_items(graph)
        else:
            self._build_items(graph)
        self._level_built, self._types_built = level, self.node_types
        self._zone_nodes = {k: it.node for k, it in self.items_by_id.items()} if self.zones else {}
        new_notes = set(self.notes) - self._note_ids
        self._note_ids = set(self.notes)
        if self._write_new_note and len(new_notes) == 1:
            self._write_new_note = False
            self.notes[next(iter(new_notes))].edit()
        named = getattr(self, "_name_new_box", None)
        if named is not None and len(set(self.boxes) - named) == 1:  # Shift+O: type the new box's name
            self._name_new_box = None
            bid = next(iter(set(self.boxes) - named))
            QTimer.singleShot(0, self, lambda: bid in self.boxes and self.rename_box(self.boxes[bid]))
        self._syncing = False
        items = self.items_rect()
        r = items.adjusted(-400, -300, 400, 300)
        if had_items:
            # the scene rect always holds what is on screen: a scene rect smaller than the view is centred by Qt,
            # so every added node slid the others sideways (judges 12-13, Tab-add)
            r = r.united(shown)
        self.setSceneRect(r)
        self._keep_index_rect(items)
        if had_items:
            self.centerOn(shown.center())
        now = self.mapToScene(self.viewport().rect()).boundingRect()
        if not self.user_view and not now.contains(items):
            # only when something is out of view: pan just enough if it all fits, else frame (zoom out)
            if had_items and items.width() + 80 <= now.width() and items.height() + 80 <= now.height():
                self.ensureVisible(items, 40, 40)
            else:
                self.frame_all()
        if self.lod == "near":
            self._fit_near()
        self._request_previews()
        self._request_inset()

    def _build_items(self, graph: dict) -> None:
        """Every item made afresh (the first graph, or another level shown)."""
        selected = set(self.selected_nodes())
        CARDS.clear()
        self.scene().clear()
        self.items_by_id, self.edges, self._edge_by_key = {}, [], {}
        self._n_stale, self._items_rect = 0, None
        self._insert_hint = None
        for i, n in enumerate(graph["nodes"]):
            self._add_node(n, i, n["id"] in selected)
        shown_nodes = {n["id"]: n for n in graph["nodes"]}
        self._node_src, self._node_list = shown_nodes, graph["nodes"]
        self._order = {k: i for i, k in enumerate(shown_nodes)}
        self.zones = NZ.find(graph)  # for-each, repeat and simulation zones (N4): drawn as regions, not wires
        self._edge_list = graph["edges"]
        for e in graph["edges"]:
            self._add_edge(e, shown_nodes)
        self.edges = list(self._edge_by_key.values())
        D.build(self, graph)  # network boxes, sticky notes, reroute dots
        self._decor_src = (graph.get("boxes"), graph.get("notes"))

    def _update_items(self, graph: dict) -> None:
        """Bring the items in line with ``graph`` on the level they already show, touching only what changed:
        each record is compared with the one its item was made from, so an edit to one node touches one item.
        When the nodes come in the same order (most edits) they are compared in runs of CHUNK, in C."""
        items = self.items_by_id
        nodes = graph["nodes"]
        new = self._shown_by_id if graph is self._graph and len(self._shown_by_id) == len(nodes) else {
            n["id"]: n for n in nodes}
        fresh: set[str] = set()  # made or made again: their wires are made again too
        touched = False
        moved_or_gone = False
        pairs = self._changed_in_place(nodes, self._node_list)
        if pairs is None:  # nodes came or went, or the order changed: by id
            src = self._node_src
            for k in [k for k in src if k not in new]:
                moved_or_gone |= self._on_bounds_edge(items[k])
                self._remove_node(items.pop(k))
                touched = True
            pairs = []
            for k, n in new.items():
                o = src.get(k)
                if o is None:
                    self._add_node(n, 0, False)
                    fresh.add(k)
                    touched = True
                elif o is not n and o != n:
                    pairs.append((n, o))
        for n, o in pairs:
            touched = True
            k = n["id"]
            it = items[k]
            if n.get("type") != o.get("type") or bool(n.get("subnet")) != bool(o.get("subnet")):
                sel = it.isSelected()
                self._remove_node(items.pop(k))
                self._add_node(n, 0, sel)
                fresh.add(k)
                moved_or_gone = True
            else:
                moved_or_gone |= self._refresh_node(it, n)
        if fresh:  # the dict keeps graph order for those who walk it (new ones were added at the end)
            self.items_by_id = items = {k: items[k] for k in new}
        self._node_src, self._node_list = new, nodes
        if touched:
            self._order = {k: i for i, k in enumerate(new)}
        edges_same = not fresh and graph["edges"] == self._edge_list  # compared in C
        if not edges_same or fresh or self.zones:
            self.zones = NZ.find(graph)
        self._edge_list = graph["edges"]
        if not edges_same:
            self._update_wires(graph, new, fresh)
            touched = True
        if touched and (self.boxes or self.notes or graph.get("boxes") or graph.get("notes")) or (
                graph.get("boxes"), graph.get("notes")) != self._decor_src:
            self._rebuild_decor(graph)
        if moved_or_gone:
            self._items_rect = None  # measured again when next asked (a node on the edge moved in, or went)

    CHUNK = 256

    @classmethod
    def _changed_in_place(cls, now: list, was: list) -> list[tuple] | None:
        """(new, old) records that differ, when ``now`` holds the same ids in the same order as ``was``; else
        None. Runs of CHUNK records are compared as lists (in C) and only an unequal run is looked into."""
        if len(now) != len(was):
            return None
        out = []
        c = cls.CHUNK
        for i in range(0, len(now), c):
            a, b = now[i:i + c], was[i:i + c]
            if a == b:
                continue
            for n, o in zip(a, b):
                if n is o:
                    continue
                if n.get("id") != o.get("id"):
                    return None
                if n != o:
                    out.append((n, o))
        return out

    def _update_wires(self, graph: dict, new: dict, fresh: set) -> None:
        """Wires gone, changed (dots, mode) or touching a node made again are made again; new ones added."""
        wanted: dict[tuple, dict] = {(e["from"], e["out"], e["to"], e["in"]): e for e in graph["edges"]}
        for key, ei in list(self._edge_by_key.items()):
            e = wanted.get(key)
            if e is None or key[0] in fresh or key[2] in fresh or (e is not ei.edge and e != ei.edge):
                self._remove_edge(ei)
                del self._edge_by_key[key]
        for key, e in wanted.items():
            if key not in self._edge_by_key:
                edge = self._add_edge(e, new)
                if edge is not None:
                    edge.make_dots()
        self.edges = list(self._edge_by_key.values())

    def _on_bounds_edge(self, item: NodeItem) -> bool:
        """Whether a node touches the kept bounds (moving or removing it may shrink them)."""
        r = self._items_rect
        return r is None or not r.adjusted(1, 1, -1, -1).contains(item.sceneBoundingRect())

    def _add_node(self, n: dict, order: int, selected: bool) -> NodeItem:
        status = ((n.get("status") or {}) if n.get("kind") == "subnet" or self.asset_look is not None
                  else self.status.get(n["id"], {}))
        item = NodeItem(n, self.node_types.get(n["type"]), self.lod, status)
        item.look.cooking = n["id"] in self._cooking
        item.look.flash = n["id"] in self._flash
        item.preview = self._wants_preview(item)
        if item.preview:
            item.relayout()
        self.scene().addItem(item)
        if selected:
            item.setSelected(True)
        self.items_by_id[n["id"]] = item
        self._bounds_grew(item)
        return item

    def _refresh_node(self, it: NodeItem, n: dict) -> bool:
        """A node whose record changed (a setting, its name, flags, ports, place). True when it moved."""
        it.node = n
        it.ntype = self.node_types.get(n["type"]) or {}
        it.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, not (n.get("rail") or n.get("read_only")))
        if n.get("kind") == "subnet" or self.asset_look is not None:
            it.status = n.get("status") or {}
        it._tip_stale = True
        if it._hover:
            it.setToolTip(it._base_tip)
        moved = False
        pos = to_view(n["pos"])
        if pos != it.pos():
            moved = self._on_bounds_edge(it)  # it may have left an edge of the bounds: measure them again
            it.setPos(pos)
        it.preview = self._wants_preview(it)
        it.relayout()
        for e in it.edges:  # a port's type or the bypass flag changes how its wires look
            e.type = e.a.socket_type(e.edge["out"])
            e.update()
        return moved

    def _remove_node(self, it: NodeItem) -> None:
        for e in list(it.edges):
            key = (e.edge["from"], e.edge["out"], e.edge["to"], e.edge["in"])
            if self._edge_by_key.get(key) is e:
                del self._edge_by_key[key]
            self._remove_edge(e)
        if it.box is not None and it in it.box.members:
            it.box.members.remove(it)
        if it.stale:
            self._n_stale -= 1
        CARDS.drop(it)
        self.scene().removeItem(it)

    @classmethod
    def _changed_status(cls, prev: dict, now: dict) -> list[str]:
        """Node ids whose status differs between two get_node_status maps (also ids only in one of them)."""
        pk, nk = list(prev), list(now)
        if pk != nk:
            keys = [k for k, st in now.items() if st != prev.get(k)]
            return keys + [k for k in prev if k not in now]
        pv, nv = list(prev.values()), list(now.values())
        keys: list[str] = []
        c = cls.CHUNK
        for i in range(0, len(nv), c):
            if nv[i:i + c] != pv[i:i + c]:
                keys += [k for k, a, b in zip(nk[i:i + c], nv[i:i + c], pv[i:i + c]) if a is not b and a != b]
        return keys

    def _has_subnets(self) -> bool:
        if getattr(self, "_subnets_gen", None) != self._model_gen_graph:
            self._subnets_gen = self._model_gen_graph
            # subnet nodes are made only by nets.view, for a graph with nets: no nets, no scan of every node
            self._subnets = bool((self._graph or {}).get("nets")) and any(
                n.get("kind") == "subnet" for n in self._node_src.values())
        return self._subnets

    def _add_edge(self, e: dict, shown_nodes: dict) -> EdgeItem | None:
        a, b = self.items_by_id.get(e["from"]), self.items_by_id.get(e["to"])
        if NZ.is_zone_wire(e, shown_nodes) or not (a and b):
            return None
        edge = EdgeItem(e, a, b)
        self.scene().addItem(edge)
        self._edge_by_key[(e["from"], e["out"], e["to"], e["in"])] = edge
        return edge

    def _remove_edge(self, e: EdgeItem) -> None:
        for end in (e.a, e.b):
            if e in end.edges:
                end.edges.remove(e)
        for d in e.dots:
            if d.scene() is not None:
                self.scene().removeItem(d)
        e.dots = []
        if self._insert_hint is e:
            self._insert_hint = None
        if e.scene() is not None:
            self.scene().removeItem(e)

    def _rebuild_decor(self, graph: dict) -> None:
        """Boxes and notes made again (there are few): who holds which node, folds and sizes follow the graph."""
        was_held = [m for b in self.boxes.values() for m in b.members]
        for b in list(self.boxes.values()):
            for m in b.members:
                m.box = None
                m.setVisible(True)
            self.scene().removeItem(b)
        for nt in list(self.notes.values()):
            self.scene().removeItem(nt)
        D.build_decor(self, graph)
        for m in {id(m): m for m in [*was_held, *(m for b in self.boxes.values() for m in b.members)]}.values():
            for e in m.edges:  # a wire in or out of a folded box ends at its bar, or is hidden inside it
                e.update_path()
        if self._decor_src != (graph.get("boxes"), graph.get("notes")):
            self._items_rect = None
        self._decor_src = (graph.get("boxes"), graph.get("notes"))

    def items_rect(self) -> QRectF:
        """What the nodes, boxes and notes cover, in scene units (kept, not measured every frame)."""
        if self._items_rect is None:
            r = QRectF()
            if self.items_by_id:
                x0 = y0 = math.inf
                x1 = y1 = -math.inf
                for it in self.items_by_id.values():
                    x, y, lay = it.x(), it.y(), it._lay
                    x0, y0 = min(x0, x), min(y0, y)
                    x1, y1 = max(x1, x + lay.w), max(y1, y + lay.h)
                pad = L.SOCKET + 6
                r = QRectF(QPointF(x0 - pad, y0 - 10), QPointF(x1 + pad, y1 + 16))
            dots = [d for e in self.edges if e.dots for d in e.dots]
            for d in (*self.boxes.values(), *self.notes.values(), *dots):
                r = r.united(d.sceneBoundingRect()) if r.isValid() else d.sceneBoundingRect()
            self._items_rect = r
        return self._items_rect

    def _bounds_grew(self, item) -> None:
        """A node moved, grew or arrived: the kept bounds take it in (they shrink at the next edit)."""
        r = self._items_rect
        if r is not None:
            b = item.sceneBoundingRect()
            if not r.contains(b):
                self._items_rect = r.united(b) if r.isValid() else b
                self._keep_index_rect(self._items_rect)

    def _keep_index_rect(self, r: QRectF) -> None:
        """The scene's own rect (its index's), set and roomy. Left unset, Qt measures every item's bounds again on
        a scroll or a query whenever an item changed (a view that isn't on a screen never settles that: 400 ms
        frames at 50k nodes on a runner without a desktop). Room to grow, so a drag past it rebuilds the index
        rarely."""
        if not r.isValid() or (self._index_rect is not None and self._index_rect.contains(r)):
            return
        w, h = max(r.width(), 4000.0), max(r.height(), 4000.0)
        self._index_rect = r.adjusted(-w, -h, w, h)
        self.scene().setSceneRect(self._index_rect)

    # -- levels (node networks N3) ----------------------------------------------------------------------
    def _shown_graph(self, graph: dict) -> dict:
        """The level of ``graph`` to draw: the asset looked into, the current subnet or the top level."""
        if self.asset_look is not None:
            look = self.asset_look
            nodes = [{**{k: v for k, v in n.items() if k != "flags"}, "read_only": True} for n in look["nodes"]]
            self._path = N.path(self._data(graph), self.current_net) + [
                {"id": "__asset__", "label": f"{look['label']} v{look['version']} · read only"}]
            return {"nodes": nodes, "edges": look["edges"]}
        data = self._data(graph)
        if self.pending_net is not None and self.pending_net in N.nets(data):  # a subnet a command just made
            self.current_net, self.pending_net = self.pending_net, None
            self.user_view = False
            self.levelChanged.emit(self.current_net)
            QTimer.singleShot(0, self, self.frame_all)
        if self.current_net is not None and self.current_net not in N.nets(data):
            # the subnet went away (undo, unpack, an asset saved): the nearest level still there
            alive = [k for k in self._chain if k in N.nets(data)]
            self.current_net = alive[-1] if alive else None
            self.levelChanged.emit(self.current_net)
        self._chain = N.chain(data, self.current_net)
        self._path = N.path(data, self.current_net)
        if not N.nets(data):
            self._shown_by_id = data["nodes"]  # the shown level is the whole graph: its nodes by id are these
            return graph
        v = N.view(graph, data, self.current_net, self.status)
        return {**graph, "nodes": v["nodes"], "edges": v["edges"]}

    @staticmethod
    def _data(graph: dict | None) -> dict:
        """describe_graph as the graph data core/nets.py reads (nodes by id with their ``net``, nets, display)."""
        graph = graph or {"nodes": [], "edges": []}
        return {"nodes": {n["id"]: n for n in graph["nodes"]}, "nets": graph.get("nets") or {},
                "display": graph.get("display")}

    def subnet_record(self, net: str | None = None) -> dict | None:
        net = self.current_net if net is None else net
        return N.nets(self._data(self._graph)).get(net) if net else None

    def enter(self, net: str | None) -> None:
        """Show subnet ``net`` (None: the top level), framed."""
        if net is not None and net not in N.nets(self._data(self._graph)):
            return
        self.asset_look = None
        self._help = None
        self.current_net = net
        self.user_view = False
        self.levelChanged.emit(net)
        self.set_graph(self._graph or {"nodes": [], "edges": []})
        self.frame_all()

    def dive(self, node_id: str | None = None) -> bool:
        """Enter: into the subnet (or the asset, read only) under the cursor or selected."""
        if self.asset_look is not None:
            self.message.emit("This is inside an asset: E edits it in place, U goes back up")
            return False
        item = self.items_by_id.get(node_id) if node_id else self._node_under_cursor()
        if item is None:
            self.message.emit("Select a subnet or an asset and press Enter to go inside")
            return False
        n = item.node
        if n.get("subnet"):
            self.enter(n["id"])
            return True
        if str(n.get("type", "")).startswith("asset.") and self.asset_provider is not None:
            try:
                self.asset_look = self.asset_provider(n["id"])
            except Exception as e:  # noqa: BLE001 - say why instead of doing nothing
                self.message.emit(str(e))
                return False
            self.asset_look["node"] = n["id"]
            self._help = None
            self.user_view = False
            self.set_graph(self._graph or {"nodes": [], "edges": []})
            self.frame_all()
            self.message.emit(f"Inside {self.asset_look['label']}, read only: E edits it in place, U goes back up")
            return True
        self.message.emit(f"{n.get('title', n['id'])} has no network inside: Enter goes into subnets and assets")
        return False

    def go_up(self) -> bool:
        """U: back to the level above, with the subnet (or asset) you came from selected."""
        if self.asset_look is not None:
            came = self.asset_look.get("node")
            self.asset_look = None
            self.user_view = False
            self.set_graph(self._graph or {"nodes": [], "edges": []})
            self.frame_all()
            self.select_node(came)
            return True
        if self.current_net is None:
            self.message.emit("Already at the top level of the scene")
            return False
        came = self.current_net
        self.enter((self.subnet_record(came) or {}).get(N.KEY))
        self.select_node(came)
        return True

    def path(self) -> list[dict]:
        """Where the view is: the path bar's crumbs, from the scene down."""
        return list(self._path)

    def _bar_buttons(self) -> list[tuple[str, str, bool]]:
        out = []
        if self.asset_look is not None:
            out.append(("edit", "Edit in place  E", False))
        rec = self.subnet_record()
        if rec and rec.get("asset") and self.asset_look is None:
            v = rec["asset"].get("version", 1)
            out += [("save", f"Save as v{v + 1}", False), ("putback", "Put back", False)]
        if self.full_view:
            out.append(("full", "Drawer", True))
        return out

    def _bar_info(self) -> list[tuple[str, bool]]:
        if self._bar_stats is None or self._bar_stats[0] != self._model_gen:  # painted every frame: kept per edit
            items = [i for i in self.items_by_id.values() if not i.node.get("rail")]
            ms = sum(float(i.status.get("cook_ms") or 0.0) for i in items if i.node.get("kind") != "subnet")
            self._bar_stats = (self._model_gen, len(items), ms)
        n, ms = self._bar_stats[1], self._bar_stats[2]
        out = [("network  ", False), (str(n), True), (" node" + ("s" if n != 1 else ""), False)]
        if ms and self.asset_look is None:
            out += [("  ·  cook ", False), (L._ms(ms), True)]
        return out

    def _bar_shown(self) -> bool:
        return self.full_view or self.current_net is not None or self.asset_look is not None

    def _bar_action(self, act: tuple) -> None:
        kind, key = act
        if kind == "crumb":
            if self.asset_look is not None and key == self.current_net:
                self.go_up()
            else:
                self.enter(key)
        elif key == "edit" and self.asset_look is not None:
            self.editAssetRequested.emit(self.asset_look["node"])
        elif key in ("save", "putback") and self.current_net:
            self.finishAssetRequested.emit(self.current_net, key == "save")
        elif key == "full":
            self.fullViewRequested.emit()

    def collapse_selected(self) -> None:
        picked = [k for k in self.selected_nodes() if not self.items_by_id[k].node.get("rail")]
        if self.asset_look is not None:
            self.message.emit("Inside an asset nothing changes until E opens it to edit")
        elif not picked:
            self.message.emit("Select nodes, then Ctrl+G groups them in a subnet of their own")
        else:
            self.collapseRequested.emit(picked)

    # -- help card (F1) ---------------------------------------------------------------------------------------
    def show_help(self, node_id: str | None) -> dict | None:
        """The help card for a node's type (None hides it). Returns the card."""
        item = self.items_by_id.get(node_id) if node_id else None
        if item is None or item.node.get("rail"):
            self._help = None
            self.viewport().update()
            return None
        n = item.node
        if n.get("subnet"):
            prm = ", ".join(n.get("params", {})) or "none yet (drag a setting from the Lens onto it)"
            card = {"type": "subnet", "label": n.get("title", n["id"]), "category": "subnet", "version": 1,
                    "help": f"{n.get('summary', '')}. A subnet keeps part of the network in a network of its own: "
                            f"Enter goes in, U comes back up, Shift+C makes one from selected nodes. "
                            f"Settings shown on it: {prm}.",
                    "sentence": "", "inputs": [], "outputs": [], "params": [], "example": {}}
        elif self.help_provider is not None:
            try:
                card = self.help_provider(n["type"])
            except Exception as e:  # noqa: BLE001
                self.message.emit(str(e))
                return None
        else:
            return None
        card["node"] = n["id"]
        self._help = card
        self.viewport().update()
        return card

    # -- the shot inset (full view) -------------------------------------------------------------------------
    def _request_inset(self) -> None:
        if not self.full_view or self.preview_provider is None or self._graph is None:
            return
        disp = self._graph.get("display")
        key = ("__inset__", disp, self.status.get(disp, {}).get("key"))
        if disp is None or key == self._inset_key:
            if disp is None:
                self._inset_img, self._inset_key = None, None
            return
        self._inset_key = key
        _pool().submit(_draw_inset, self.preview_provider, key, max(1.0, self.devicePixelRatioF()), self._preview_done)

    def set_full_view(self, on: bool) -> None:
        self.full_view = bool(on)
        self._inset_key = None
        self._request_inset()
        self.viewport().update()

    def scrollContentsBy(self, dx, dy):
        super().scrollContentsBy(dx, dy)
        self._shown = self.mapToScene(self.viewport().rect()).boundingRect()  # pans count for the re-fit rule
        self.refresh_visible(margin=not self._zooming)

    def resizeEvent(self, e):
        before = getattr(self, "_shown", None)  # what the viewport showed after the last resize or paint
        super().resizeEvent(e)
        self.refresh_visible()
        items = self.items_rect()
        now = self.mapToScene(self.viewport().rect()).boundingRect()
        self._shown = now
        # re-fit when the view framed everything and a resize (a drawer sliding, the window) cut some off, even
        # after the user panned (judges r12: no re-fit on resize)
        if not self.user_view or (before is not None and before.contains(items) and not now.contains(items)):
            self.frame_all()

    def set_status(self, status: dict[str, dict]) -> None:
        """What every node says (sentence, counts, cook time, lamp, problems), from get_node_status()["nodes"]."""
        with _no_gc():
            self._set_status(status)

    def _set_status(self, status: dict[str, dict]) -> None:
        prev, self.status = self.status, dict(status)
        self._model_gen += 1
        changed: list[NodeItem] = []
        if self.asset_look is None:  # inside an asset the ids are the definition's, not the scene's
            items = self.items_by_id
            # only nodes whose words, counts or lamps changed are touched: compared in runs, in C (not 50k items)
            keys = self._changed_status(prev, self.status)
            for k in keys:
                item = items.get(k)
                if item is None or item.node.get("kind") == "subnet":
                    continue
                st = self.status.get(k, {})
                if st == item.status:
                    continue
                item.set_status(st)
                changed.append(item)
            for item in items.values() if self._has_subnets() else ():
                n = item.node
                if n.get("kind") != "subnet":
                    continue
                outs = {p: v for p, v in n.get("ports", {}).items() if p in n.get("outputs", [])}
                st = N.status_of(self.status, n.get("holds", []), outs) if n.get("subnet") else {}
                if st != item.status:
                    item.set_status(st)
                    changed.append(item)
            for item in changed:
                if item.preview != self._wants_preview(item):
                    item.preview = self._wants_preview(item)
                    item.relayout()
        for item in changed:
            for e in item.edges:
                e.update()
        if self.zones:
            self.viewport().update()  # zone headers show the passes of the last cook
        self._request_previews()
        self._request_inset()

    # -- zoom levels (node networks N1) ---------------------------------------------------------------
    def lod_for(self, scale: float) -> str:
        """The zoom level for a view scale, with a little hysteresis around the current one."""
        if self.lod_lock:
            return self.lod_lock
        far = LOD_FAR + (LOD_SLACK if self.lod == "far" else 0.0)
        near = LOD_NEAR - (LOD_SLACK if self.lod == "near" else 0.0)
        return "far" if scale < far else "near" if scale >= near else "mid"

    def set_lod_lock(self, lod: str | None) -> None:
        """Hold every node at one zoom level (a drawer: "far"), or None to follow the zoom again."""
        self.lod_lock = lod if lod in L.LODS else None
        self._update_lod()

    def _update_lod(self) -> None:
        lod = self.lod_for(self.transform().m11())
        if lod == self.lod:
            return
        self.lod = lod
        for item in self.items_by_id.values():
            item.lod = lod  # first: _wants_preview reads the item's level (near -> mid stops its preview)
            item.preview = self._wants_preview(item)
        self._fit_near()
        self._request_previews()

    LAYOUT_MARGIN = 400.0  # editor units around the view also laid out (a stale card may be 60 units narrower)

    def _fit_near(self) -> None:
        """Lay the nodes out for the level shown. Near level: each node grows (settings, preview) only into the
        free space below it, so it never covers a neighbour; a selected node shows everything and sits on top.

        Only the nodes on screen (and a margin) are laid out now; the rest when they scroll into view
        (refresh_visible) or when anything reads their layout (NodeItem.lay), so crossing a zoom level or
        clicking at near costs the nodes shown, not all of them. A hidden view lays everything out at once."""
        for it in self.items_by_id.values():
            it.stale = True
        self._n_stale = len(self.items_by_id)
        self._sel_last = set(self.selected_nodes())
        self.refresh_visible()

    def _near_moved(self, spots: list[QPointF]) -> None:
        """Near level, nodes moved from and to ``spots``: only the nodes whose room below they can change (in the
        columns above those spots, and the moved ones) lay out again, not all of them."""
        top = self.items_rect().top()
        pad = L.W["near"] - L.W["far"] + L.SOCKET + 30
        for at in spots:
            col = QRectF(QPointF(at.x() - L.W["near"] - pad, top - 1), QPointF(at.x() + L.W["near"] + pad, at.y() + 1))
            for it in self.scene().items(col, BOUNDS):
                if isinstance(it, NodeItem) and not it.stale:
                    it.stale = True
                    self._n_stale += 1
        self.refresh_visible()

    def _refit_selection(self) -> None:
        """Near level, the selection changed: only the nodes picked or let go lay out again (a selected node
        shows everything and sits on top; the others' room below does not depend on the selection)."""
        now = set(self.selected_nodes())
        for k in now ^ getattr(self, "_sel_last", set()):
            it = self.items_by_id.get(k)
            if it is not None:
                self._lay_out(it)
        self._sel_last = now

    def refresh_visible(self, margin: bool = True) -> None:
        """Lay out the stale nodes now on screen and LAYOUT_MARGIN around it (see _fit_near). While the wheel
        turns only the screen itself: the margin waits for the wheel to rest."""
        if self._n_stale <= 0:
            return
        if self.isVisible():
            r = self.mapToScene(self.viewport().rect()).boundingRect()
            m = self.LAYOUT_MARGIN if margin else 0.0
            todo = [i for i in self.scene().items(r.adjusted(-m, -m, m, m), BOUNDS) if isinstance(i, NodeItem)
                    and i.stale]
        else:
            todo = [i for i in self.items_by_id.values() if i.stale]
        for it in todo:
            if it.stale:
                self._lay_out(it)

    def _lay_out(self, it: NodeItem) -> None:
        """One node laid out for the level shown (near: its room below, or all it needs when selected)."""
        if it.stale:
            it.stale = False
            self._n_stale -= 1
        near = self.lod == "near"
        if near and not it.isSelected():
            it.room = self._room_below(it)
            it.setZValue(0)
        else:
            it.room = float("inf")
            it.setZValue(1 if near else 0)
        it.relayout()

    def _room_below(self, it: NodeItem) -> float:
        """How far a near node may grow down before it would reach the next node below it: the nodes in the
        column under it come from the scene's index, not from every node (the same rooms as the all-pairs scan
        this replaced, checked in tests/app/test_node_editor_scale.py)."""
        base = L.layout(it.node, it.status, "near", _tokens(), it.ntype, room=0.0).h
        w = L.W["near"]  # every near card is this wide (a stale neighbour may still be laid out for far)
        x, y = it.x(), it.y()
        x0, x1, top = x - 12, x + w + 12, y + base
        bottom = max(self.items_rect().bottom(), y + 2)
        best = None
        pad = L.W["near"] - L.W["far"] + L.SOCKET + 30  # a stale neighbour's bounds may still be far-sized
        for o in self.scene().items(QRectF(QPointF(x0 - pad, y + 1), QPointF(x1 + pad, bottom)), BOUNDS):
            if o is it or not isinstance(o, NodeItem):
                continue
            oy, ox = o.y(), o.x()
            if oy >= y + 1 and ox < x1 and ox + w > x0 and (best is None or oy < best):
                best = oy
        return max(0.0, best - top - 16) if best is not None else float("inf")

    # -- previews (near level, P) ---------------------------------------------------------------------
    def _wants_preview(self, item: NodeItem) -> bool:
        if item.lod != "near" and self.lod != "near":
            return False
        types = item.node.get("socket_types", {})
        if self.preview_provider is None or not any(types.get(o) in SHOWN for o in item.node.get("outputs", [])):
            return False
        return self._preview_on.get(item.node["id"], not item.heavy)

    def clear_scrubs(self) -> None:
        """Drop the values scrub fields show ahead of the graph (an edit was refused)."""
        for item in self.items_by_id.values():
            if item.look.scrub:
                item.look.scrub.clear()
                item.update()

    def toggle_preview(self, node_id: str) -> bool:
        """P: show or hide a node's preview (near level). Returns whether it is on now."""
        item = self.items_by_id.get(node_id)
        if item is None:
            return False
        on = not self._preview_on.get(node_id, not item.heavy)  # the stored choice, at any zoom level
        self._preview_on[node_id] = on
        item.preview = on and self.lod == "near" and self.preview_provider is not None
        item.relayout()
        if on and self.lod != "near":
            self.message.emit("Previews show when you zoom in close (near level)")
        self._request_previews()
        return on

    def _request_previews(self) -> None:
        if self.preview_provider is None:
            return
        for k, item in self.items_by_id.items():
            if not item.preview:
                continue
            key = (k, item.status.get("key"))
            img = self._previews.get(key)
            item.look.preview_image = img
            # a failed preview (None kept) shows "no preview" until the node's content changes, not drawn again
            if key not in self._previews and key not in self._preview_jobs and key[1] is not None:
                self._preview_jobs.add(key)
                item.look.preview_pending = True
                _pool().submit(_draw_preview, self.preview_provider, key, max(1.0, self.devicePixelRatioF()),
                               self._preview_done)
            item.update()

    def _on_preview(self, key: tuple, img) -> None:
        if key and key[0] == "__inset__":
            if key == self._inset_key:
                self._inset_img = img
                self.viewport().update()
            return
        self._preview_jobs.discard(key)
        if len(self._previews) > 256:
            self._previews.clear()
        self._previews[key] = img
        item = self.items_by_id.get(key[0])
        if item is not None and item.status.get("key") == key[1]:
            item.look.preview_image = img
            item.look.preview_pending = False
            item.update()

    # -- cooking ----------------------------------------------------------------------------------------
    def set_cooking(self, node_ids) -> None:
        """Nodes cooking now: amber lamps, and a dot runs along the wires into them (only while cooking)."""
        was, self._cooking = self._cooking, set(node_ids or ())
        for k in was ^ self._cooking:  # only the nodes that started or stopped
            item = self.items_by_id.get(k)
            if item is not None:
                item.look.cooking = k in self._cooking
                item.update()
                if not item.look.cooking:
                    for e in item.edges:
                        if e.b is item and e.dot is not None:
                            e.dot = None
                            e.update()
        if self._cooking:
            self._dot_timer.start()
        else:
            self._dot_timer.stop()

    def _step_dots(self) -> None:
        self._dot_t = (self._dot_t + 0.04) % 1.0
        for k in self._cooking:  # the wires into cooking nodes, not every wire
            item = self.items_by_id.get(k)
            for e in item.edges if item is not None else ():
                if e.b is item:
                    e.dot = self._dot_t
                    e.update()

    def downstream(self, node_id: str) -> set[str]:
        """A node and everything it feeds (the nodes an edit to it makes cook again)."""
        out, todo = set(), [node_id]
        while todo:
            k = todo.pop()
            if k in out:
                continue
            out.add(k)
            item = self.items_by_id.get(k)
            todo += [e.b.node["id"] for e in (item.edges if item is not None else ()) if e.a is item]
        return out

    def select_object(self, name: str | None) -> None:
        self._syncing = True
        self._deselect_nodes()
        if name is not None:
            for item in self.items_by_id.values():
                if item.node.get("object") == name:
                    item.setSelected(True)
        self._syncing = False
        if self.lod == "near":
            self._refit_selection()

    FLASH_MS = 1000

    def flash_node(self, node_id: str) -> None:
        """Ring a node for a second (after a viewport handle changed it), even across a graph refresh."""
        self._flash.add(node_id)
        self._set_flash(node_id, True)
        QTimer.singleShot(self.FLASH_MS, self, lambda: self._unflash(node_id))  # dies with the view

    def _unflash(self, node_id: str) -> None:
        self._flash.discard(node_id)
        self._set_flash(node_id, False)

    def _set_flash(self, node_id: str, on: bool) -> None:
        item = self.items_by_id.get(node_id)
        if item is not None:
            item.flash = on
            item.update()

    def select_node(self, node_id: str | None) -> None:
        if node_id is not None and node_id not in self.items_by_id and self._graph is not None:
            node_id = N.rep(self._data(self._graph), node_id, self.current_net)  # inside a subnet: the subnet
        self._syncing = True
        self._deselect_nodes()
        if node_id in self.items_by_id:
            self.items_by_id[node_id].setSelected(True)
        self._syncing = False
        if self.lod == "near":
            self._refit_selection()

    def _deselect_nodes(self) -> None:
        """Let go of the selected nodes (a selected wire, box, note or dot stays selected)."""
        for i in self.scene().selectedItems():
            if isinstance(i, NodeItem):
                i.setSelected(False)

    def go_to(self, node_id: str) -> bool:
        """Show a node wherever it is: on its own level, selected and in the middle, as if it had been clicked there."""
        n = self._data(self._graph)["nodes"].get(node_id)
        if n is None:
            return False
        if self.asset_look is not None or n.get(N.KEY) != self.current_net:
            self.enter(n.get(N.KEY))
        self.select_node(node_id)
        self.user_view = True
        self.frame_selected()
        self._on_selection()
        self.flash_node(node_id)
        return node_id in self.items_by_id

    def selected_link(self) -> dict | None:
        for e in self.edges:
            if e.isSelected():
                return e.edge.get("real", e.edge)  # a wire drawn to a subnet stands for the real one inside
        return None

    def selected_nodes(self) -> list[str]:
        """The selected nodes' ids in graph order (from the scene's selection: a drag reads it every move)."""
        sel = [i.node["id"] for i in self.scene().selectedItems() if isinstance(i, NodeItem)]
        sel.sort(key=lambda k: self._order.get(k, 0))
        return sel

    # framing never zooms out past this: at 75 % node words were 7-9 px (handoff r13); a graph too big to fit
    # centres on the selected node instead, and the wheel still zooms further out. Far nodes write bigger
    # (16 px names, 14 px numbers), so a framed drawer may go to 75 % and still keep 12 px.
    MIN_FRAME = 0.9
    MIN_FRAME_FAR = 0.75

    def frame_all(self, whole: bool = False) -> None:
        """Fit the nodes in the view. By itself it stays readable (never below MIN_FRAME); ``whole``, the Frame all
        button and its keys, shows every node however small, as asked."""
        if self.drawer and not whole and not self.lod_lock and self.items_by_id:
            self._frame_drawer()
            return
        r = self.items_rect().adjusted(-40, -40, 40, 40)
        if r.isValid():
            self._update_lod()  # the level framing will show (a drawer: far), so the frame fits its sizes
            r = self.items_rect().adjusted(-40, -40, 40, 40)
            self.fitInView(r, Qt.AspectRatioMode.KeepAspectRatio)
            s = self.transform().m11()
            least = 0.0 if whole else self.MIN_FRAME_FAR if self.lod == "far" and (self.drawer or self.lod_lock) else self.MIN_FRAME
            if s > 1.2 or s < least:  # stay readable (never bigger than 120 % either)
                self.resetTransform()
                k = min(max(s, least), 1.2)
                self.scale(k, k)
                picked = [self.items_by_id[n] for n in self.selected_nodes()]
                if not picked and k > s:  # it does not all fit: show where the shot comes from (the display node)
                    picked = [i for i in self.items_by_id.values() if i.flags.get("display")]
                self.centerOn(picked[0].sceneBoundingRect().center() if picked and k > s else r.center())
        self._update_lod()

    DRAWER_FRAME, DRAWER_AIR = 0.82, 5.0  # the smallest scale that shows a node's details, and px left free at the edges

    def _frame_drawer(self) -> None:
        """A low, wide drawer: the nearest zoom that fits the whole graph. A graph too big for that at a scale that still shows
        the nodes' details is framed around the selected (or display) node, with as many of its neighbours as fit whole."""
        self.resetTransform()
        self._update_lod()  # the nodes' sizes with their details, which stay down to DRAWER_FRAME
        room = QSizeF(max(1.0, self.viewport().width() - 2 * self.DRAWER_AIR), max(1.0, self.viewport().height() - 2 * self.DRAWER_AIR))

        def scale(r: QRectF) -> float:
            return min(room.width() / max(1.0, r.width()), room.height() / max(1.0, r.height()))

        r = self.items_rect()
        if scale(r) < self.DRAWER_FRAME:
            items = list(self.items_by_id.values())
            first = next((self.items_by_id[n] for n in self.selected_nodes()), None) or next(
                (i for i in items if i.flags.get("display")), items[0])
            r = first.sceneBoundingRect()
            mid = r.center()
            for it in sorted(items, key=lambda i: (i.sceneBoundingRect().center() - mid).manhattanLength()):
                more = r.united(it.sceneBoundingRect())
                if scale(more) >= self.DRAWER_FRAME:
                    r = more
        k = min(max(scale(r), self.DRAWER_FRAME), 1.2)
        self.resetTransform()
        self.scale(k, k)
        self.centerOn(r.center())
        self._update_lod()

    def frame_selected(self) -> None:
        """F: centre the selected nodes (Houdini/Blender habit), zooming out only if they do not fit."""
        items = [self.items_by_id[k] for k in self.selected_nodes()]
        if not items:
            self.frame_all()
            return
        r = items[0].sceneBoundingRect()
        for i in items[1:]:
            r = r.united(i.sceneBoundingRect())
        r = r.adjusted(-40, -40, 40, 40)
        shown = self.mapToScene(self.viewport().rect()).boundingRect()
        if r.width() > shown.width() or r.height() > shown.height():
            self.fitInView(r, Qt.AspectRatioMode.KeepAspectRatio)
        self.centerOn(r.center())
        self._update_lod()

    def _on_selection(self) -> None:
        if self._syncing:  # a rebuild (items going away) or select_node/select_object, which fit themselves
            return
        if self.asset_look is not None:  # the definition's nodes are not the scene's
            return
        if self.lod == "near":
            self._refit_selection()
        picked = [self.items_by_id[k].node for k in self.selected_nodes() if k in self.items_by_id]
        objs = [n["object"] for n in picked if "object" in n]
        self.nodeSelected.emit(picked[0]["id"] if picked else None)
        self.objectSelected.emit(objs[0] if objs else None)

    def set_wire_style(self, style: str) -> None:
        """Curved, straight or angled wires (a Preferences setting shared by every node editor)."""
        global WIRE_STYLE
        WIRE_STYLE = style if style in WIRE_STYLES else "curved"
        for e in self.edges:
            e.update_path()

    # -- drawing ---------------------------------------------------------------------------------
    def drawBackground(self, p: QPainter, rect: QRectF) -> None:
        """The canvas and its dot grid: one tiled picture (a dot every GRID units), not a dot per grid point."""
        key = (_canvas_colour().rgba(), TOKENS["node.grid"])
        if self._grid is None or self._grid[0] != key:
            self._grid = (key, _grid_brush())
        if self.transform().m11() < OVERVIEW:  # the dots would be under a pixel, a shimmer: plain canvas
            p.fillRect(rect, _canvas_colour())
        else:
            p.fillRect(rect, self._grid[1])
        if self.zones:  # behind the nodes and wires: the zone regions and their header lines (N4)
            self._zone_hits = NZ.paint(p, self.zones, self.items_by_id, self.status, self._zone_nodes)

    def overflow(self) -> dict[str, bool]:
        """Which edges have nodes past them (top, bottom, left, right): the view shows a cue there."""
        items = self.items_rect()
        shown = self.mapToScene(self.viewport().rect()).boundingRect()
        if not self.items_by_id or shown.contains(items):
            return {"top": False, "bottom": False, "left": False, "right": False}
        return {"top": items.top() < shown.top() - 1, "bottom": items.bottom() > shown.bottom() + 1,
                "left": items.left() < shown.left() - 1, "right": items.right() > shown.right() + 1}

    def drawForeground(self, p: QPainter, rect: QRectF) -> None:
        """A fade and an arrow on each edge that has nodes past it, so a cut-off graph says so (judges 12-13: at
        1366 the Graph clipped node cards with no scroll cue). Middle-drag pans, Home frames all."""
        self._draw_edges(p)
        self._draw_layer(p)
        if self._info is not None and self._info[0] in self.items_by_id:  # the card goes over the edge fades
            item = self.items_by_id[self._info[0]]
            p.save()
            p.resetTransform()
            r = self.mapFromScene(item.sceneBoundingRect()).boundingRect()
            L.paint_info_card(p, QPointF(r.right() + 8, r.top()), item.node, self._info[1], _tokens(),
                              QRectF(self.viewport().rect()))
            p.restore()

    def _draw_layer(self, p: QPainter) -> None:
        """The network layer over the nodes (N3): path bar, shot inset, help card, in viewport pixels."""
        p.save()
        p.resetTransform()
        t = _tokens()
        vr = QRectF(self.viewport().rect())
        self._bar_hits = []
        if self._bar_shown():
            self._bar_hits = NN.paint_path_bar(p, QPointF(8, 8), self._path, self._bar_info(), self._bar_buttons(),
                                               t, vr.width() - 16)
        if self.full_view:
            disp = (self._graph or {}).get("display")
            title = next((n.get("title", disp) for n in (self._graph or {}).get("nodes", []) if n["id"] == disp), "")
            w, h = min(NN.INSET_W, vr.width() * 0.4), min(NN.INSET_H, vr.height() * 0.4)
            NN.paint_inset(p, QRectF(8, vr.height() - h - 8, w, h), title, self._inset_img, t,
                           "" if disp is None else "Its result has nothing to draw here (objects show in the shot)")
        self._help_hits = []
        if self._help is not None:
            item = self.items_by_id.get(self._help.get("node", ""))
            at = QPointF(vr.width() / 2 - NN.HELP_W / 2, 48)
            if item is not None:
                r = self.mapFromScene(item.sceneBoundingRect()).boundingRect()
                at = QPointF(r.right() + 8, r.top())
            self._help_hits = NN.paint_help_card(p, at, self._help, t, vr)
        p.restore()

    def _draw_edges(self, p: QPainter) -> None:
        sides = self.overflow()
        if not any(sides.values()):
            return
        p.save()
        p.resetTransform()  # viewport pixels
        w, h = self.viewport().width(), self.viewport().height()
        band = 22
        edge = _canvas_colour()
        edge.setAlpha(235)
        clear = QColor(edge)
        clear.setAlpha(0)
        arrow = QColor(TOKENS["text.dim"])
        for side, on in sides.items():
            if not on:
                continue
            if side in ("top", "bottom"):
                y0 = 0 if side == "top" else h - band
                g = QLinearGradient(0, y0 if side == "top" else h, 0, y0 + band if side == "top" else h - band)
                r = QRectF(0, y0, w, band)
                tip = QPointF(w / 2, 4 if side == "top" else h - 4)
                d = 1 if side == "top" else -1
                tri = [tip, QPointF(w / 2 - 7, tip.y() + 7 * d), QPointF(w / 2 + 7, tip.y() + 7 * d)]
            else:
                x0 = 0 if side == "left" else w - band
                g = QLinearGradient(x0 if side == "left" else w, 0, x0 + band if side == "left" else w - band, 0)
                r = QRectF(x0, 0, band, h)
                tip = QPointF(4 if side == "left" else w - 4, h / 2)
                d = 1 if side == "left" else -1
                tri = [tip, QPointF(tip.x() + 7 * d, h / 2 - 7), QPointF(tip.x() + 7 * d, h / 2 + 7)]
            g.setColorAt(0, edge)
            g.setColorAt(1, clear)
            p.fillRect(r, g)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(arrow)
            p.drawPolygon(tri)
        p.restore()

    # -- interaction ------------------------------------------------------------------------------
    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            at = e.position()
            for r, act in self._help_hits:  # the help card on top of everything
                if r.contains(at):
                    if act == ("button", "example") and self._help:
                        c = self.mapToScene(self.viewport().rect().center())
                        self.exampleRequested.emit(self._help["type"], [round(v) for v in to_graph(c)])
                        self._help = None
                        self._help_hits = []
                        self.viewport().update()
                    return
            if self._help is not None:
                self._help, self._help_hits = None, []
                self.viewport().update()
            for r, act in self._bar_hits:
                if r.contains(at):
                    self._bar_action(act)
                    return
        if e.button() == Qt.MouseButton.MiddleButton or (e.button() == Qt.MouseButton.LeftButton and e.modifiers() & Qt.KeyboardModifier.AltModifier):
            self._pan = e.position()
            self.user_view = True
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        track = False
        if e.button() == Qt.MouseButton.LeftButton and self.asset_look is None:
            sp = self.mapToScene(e.position().toPoint())
            covered = False  # a grown, selected near node on top hides the fields of the node under it
            for item in self._nodes_at(sp):
                prm = item.param_at(item.mapFromScene(sp)) if item.lod == "near" and not covered else None
                covered = covered or item.sceneBoundingRect().contains(sp)
                if prm is not None:
                    v = float(item.look.scrub.get(prm, item.node["params"].get(prm, 0.0)))
                    self._scrub = {"item": item, "param": prm, "x": e.position().x(), "start": v, "drag": False}
                    return
                hit = item.port_row_at(sp, inputs=False) or item.socket_at(sp)  # an output's words, any dot
                if "flags" in item.node and hit is None:
                    flag = item.flag_at(item.mapFromScene(sp))
                    if flag is not None:
                        self.flagToggled.emit(item.node["id"], flag)
                        return
                if hit:
                    name, is_input = hit
                    if is_input:
                        self.message.emit("Drag from an output (right side) to an input. To remove a wire, "
                                          "select it and press X")
                        return
                    tmp = QGraphicsPathItem()
                    tmp.setPen(QPen(QColor(SOCKET_COLOUR.get(item.socket_type(name), TOKENS["socket.other"])), 2, Qt.PenStyle.DashLine))
                    self.scene().addItem(tmp)
                    self._wire = (item, name, tmp)
                    self._show_wire_targets(item.socket_type(name))
                    return
            track = True
        super().mousePressEvent(e)
        if track:  # what a drag can move: the selection as the press left it (not every node and dot)
            picked = [i for i in self.scene().selectedItems()]
            self._press_pos = {i.node["id"]: QPointF(i.pos()) for i in picked if isinstance(i, NodeItem)}
            self._dot_press = {d: QPointF(d.pos()) for d in picked if isinstance(d, D.DotItem)}

    def _nodes_at(self, sp: QPointF, pad: float = 40.0) -> list[NodeItem]:
        """Nodes within ``pad`` of a scene point, top first (the scene's index: not every node)."""
        hits = [i for i in self.scene().items(QRectF(sp.x() - pad, sp.y() - pad, 2 * pad, 2 * pad), BOUNDS)
                if isinstance(i, NodeItem)]
        hits.sort(key=lambda i: (-i.zValue(), self._order.get(i.node["id"], 0)))
        return hits

    def mouseMoveEvent(self, e):
        if self._scrub is not None:
            sc = self._scrub
            dx = e.position().x() - sc["x"]
            if sc["drag"] or abs(dx) > 3:
                sc["drag"] = True
                spec = sc["item"].lay.specs.get(sc["param"], {})
                fine = 0.1 if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1.0
                sc["item"].look.scrub[sc["param"]] = scrub_value(sc["start"] + round(dx / 4) * float(
                    spec.get("step") or 0.01) * fine, spec)
                sc["item"].update()
            return
        if self._pan is not None:
            d = e.position() - self._pan
            self._pan = e.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - int(d.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - int(d.y()))
            return
        if self._wire is not None:
            item, name, tmp = self._wire
            sp = self.mapToScene(e.position().toPoint())
            tmp.setPath(wire(item.socket_pos(name, False), sp))
            # over a node that cannot take it, the wire turns red before you let go
            kind = item.socket_type(name)
            drop = self._drop_at(sp, item, kind)
            refused = drop is not None and not drop[2]
            colour = TOKENS["state.error"] if refused else SOCKET_COLOUR.get(kind, TOKENS["socket.other"])
            tmp.setPen(QPen(QColor(colour), 2, Qt.PenStyle.SolidLine if refused else Qt.PenStyle.DashLine))
            return
        super().mouseMoveEvent(e)
        if self._press_pos and e.buttons() & Qt.LeftButton:
            self._set_insert_hint(self._insert_target())

    def mouseReleaseEvent(self, e):
        if self._scrub is not None:
            sc, self._scrub = self._scrub, None
            item, prm = sc["item"], sc["param"]
            if sc["drag"]:
                v = item.look.scrub.get(prm, sc["start"])
                if v != sc["start"]:
                    self.paramChanged.emit(item.node["id"], prm, v)  # the refresh clears the shown value
                else:
                    item.look.scrub.pop(prm, None)
            else:  # a click without a drag types
                self.start_typing(item, prm)
            return
        if self._pan is not None:
            self._pan = None
            self.unsetCursor()
            return
        if self._wire is not None:
            item, name, tmp = self._wire
            self._wire = None
            self.scene().removeItem(tmp)
            self._show_wire_targets(None)
            sp = self.mapToScene(e.position().toPoint())
            kind = item.socket_type(name)
            drop = self._drop_at(sp, item, kind)
            if drop is not None:
                other, target, fits = drop
                row = other.port_row_at(sp)
                if other.node.get("subnet") and not (row and row[1]):
                    self._subnet_drop_menu(item, name, other, kind).popup(self.mapToGlobal(e.position().toPoint()))
                    return
                if fits:
                    self._link(item, name, other, target)
                    return
                # refused: say why, every time (judges 12-13: a refused wire just vanished)
                if target is not None:
                    why = f"{target.capitalize()} takes {WIRE_HELP.get(other.socket_type(target), '?')}"
                else:
                    takes = sorted({WIRE_HELP.get(other.socket_type(n), "?") for n in other.node["inputs"]})
                    why = (f"{other.node['title']} takes {' or '.join(takes)}" if takes
                           else f"{other.node['title']} has no inputs")
                self.message.emit(f"Not connected: {name.capitalize()} carries {WIRE_HELP.get(kind, kind)}; {why}")
                self.flash_node(other.node["id"])  # ring the node that said no
                return
            # on empty space: the add menu, showing only nodes that take this wire (Blender, Houdini)
            pos = [round(v) for v in to_graph(sp)]
            m = self.add_menu(sp, kind=kind, place=False, pick=lambda k: self.request(
                "create_wired_node", {"type": k, "pos": pos, "source": item.node["id"], "output": name}))
            m.popup(self.mapToGlobal(self.mapFromScene(sp)))
            self._wire_menu = m
            return
        super().mouseReleaseEvent(e)
        box, self._box_dragged = getattr(self, "_box_dragged", None), None
        if box is not None:  # a box was dragged: it and what it holds move in one step
            self._press_pos = {}
            self.box_moved(box)
            return
        pressed = [(k, self.items_by_id[k]) for k in self._press_pos if k in self.items_by_id]
        if self.grid_snap:
            for _k, i in pressed:
                i.setPos(round(i.pos().x() / GRID) * GRID, round(i.pos().y() / GRID) * GRID)
        moved = {k: to_graph(i.pos()) for k, i in pressed if not i.node.get("rail")
                 and (i.pos() - self._press_pos[k]).manhattanLength() > 0.5}
        was_at = dict(self._press_pos)
        self._press_pos = {}
        target, self._insert_hint = self._insert_hint, None
        if target is not None:
            target.hint = False
            target.update()
        was = getattr(self, "_dot_press", {})
        self._dot_press = {}
        wires = {id(d.edge): d.edge for d, at in was.items() if (d.pos() - at).manhattanLength() > 0.5}
        dots = [[*(x.edge[k] for k in ("from", "out", "to", "in")), x.dot_points()] for x in wires.values()]
        if moved and target is not None and len(moved) == 1:  # dropped on a wire: onto it, one undo step
            k = next(iter(moved))
            ed = target.edge
            self.request("insert_node", {"node": k, "source": ed["from"], "output": ed["out"], "target": ed["to"],
                                         "input": ed["in"], "pos": moved[k]})
        elif moved:
            if self.lod == "near":
                self._near_moved([*(was_at[k] for k in moved), *(self.items_by_id[k].pos() for k in moved)])
            boxes = self._box_changes(list(moved))
            if boxes or dots:  # nodes moved in or out of boxes: one undo step for the whole drag
                self.request("move_network_items", {"positions": moved, "boxes": boxes, "dots": dots})
            else:
                self.nodesMoved.emit(moved)
        elif dots:  # only reroute dots were dragged
            self.request("move_network_items", {"dots": dots})

    def _link(self, a: NodeItem, out: str, b: NodeItem, inp: str) -> None:
        """A wire drawn between two items at this level: the real sockets behind a subnet's or a rail's."""
        if b.node["id"] == N.OUT:
            self.message.emit("That wire would leave the subnet: go up (U) and wire the subnet to a node outside")
            return
        src = a.node.get("ports", {}).get(out) or [a.node["id"], out]
        dst = b.node.get("ports", {}).get(inp) or [b.node["id"], inp]
        self.linkAdded.emit(src[0], src[1], dst[0], dst[1])

    def _subnet_drop_menu(self, a: NodeItem, out: str, sub: NodeItem, kind: str) -> QMenu:
        """A wire dropped on a subnet's body: pick the input inside it to feed."""
        m = QMenu(self)
        m.setObjectName("subnetDropMenu")
        m.addSection(f"Wire into {sub.node.get('title', sub.node['id'])}")
        by_id = {n["id"]: n for n in (self._graph or {}).get("nodes", [])}
        src = a.node.get("ports", {}).get(out) or [a.node["id"], out]
        fed = {(x["to"], x["in"]) for x in (self._graph or {}).get("edges", [])}
        rows = []
        for k in sub.node.get("holds", []):
            n = by_id.get(k, {})
            for inp in n.get("inputs", []):
                if n.get("socket_types", {}).get(inp) == kind:
                    rows.append(((k, inp) in fed, n.get("title", k), k, inp))
        for taken, title, k, inp in sorted(rows):
            act = m.addAction(f"{title} · {inp}" + ("   (replaces its wire)" if taken else ""),
                              lambda k=k, inp=inp: self.linkAdded.emit(src[0], src[1], k, inp))
            act.setToolTip(f"Wire {src[0]}.{src[1]} into {k}.{inp}")
        if not rows:
            none = m.addAction(f"Nothing inside takes {WIRE_HELP.get(kind, kind)}")
            none.setEnabled(False)
        return m

    def _drop_at(self, sp: QPointF, source: NodeItem, kind: str) -> tuple[NodeItem, str | None, bool] | None:
        """The node a wire from ``source`` would land on at a point: (node, input, fits), or None off every node."""
        for other in self._nodes_at(sp):
            if other is source:
                continue
            target, fits = other.drop_target(sp, kind)
            if target is not None or QRectF(0, 0, other.w, other.h).contains(sp - other.pos()):
                return other, target, fits
        return None

    def _show_wire_targets(self, kind: str | None) -> None:
        """While a wire is drawn, inputs that take its type glow and the rest fade (None ends it)."""
        for it in self.items_by_id.values():
            it.wire_kind = kind
            it.update()

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.LeftButton:
            sp = self.mapToScene(e.position().toPoint())
            for item in self._nodes_at(sp, 1.0):
                if item.sceneBoundingRect().contains(sp) and item.shape().contains(item.mapFromScene(sp)):
                    if item.node.get("subnet") or str(item.node.get("type", "")).startswith("asset."):
                        self.dive(item.node["id"])
                        return
        super().mouseDoubleClickEvent(e)

    # a Lens setting dragged onto a subnet (or onto the path bar, inside one) is promoted to it
    def _promote_target(self, at: QPointF) -> str | None:
        if self.asset_look is not None:
            return None
        if self._bar_shown() and any(r.contains(at) for r, _a in self._bar_hits) or (
                self._bar_hits and QRectF(0, 0, self.viewport().width(), NN.BAR_H + 12).contains(at)):
            return self.current_net
        sp = self.mapToScene(at.toPoint())
        for item in self._nodes_at(sp, 1.0):
            if item.node.get("subnet") and item.sceneBoundingRect().contains(sp):
                return item.node["id"]
        return None

    def dragEnterEvent(self, e):
        if e.mimeData().hasFormat(NN.PARAM_MIME):
            e.acceptProposedAction()
            return
        super().dragEnterEvent(e)

    def dragMoveEvent(self, e):
        if e.mimeData().hasFormat(NN.PARAM_MIME):
            if self._promote_target(e.position()) is not None:
                e.acceptProposedAction()
            else:
                e.ignore()
            return
        super().dragMoveEvent(e)

    def dropEvent(self, e):
        if e.mimeData().hasFormat(NN.PARAM_MIME):
            net = self._promote_target(e.position())
            if net is not None:
                self.promoteRequested.emit(net, bytes(e.mimeData().data(NN.PARAM_MIME)).decode())
                e.acceptProposedAction()
            return
        super().dropEvent(e)

    def wheelEvent(self, e):
        f = 1.15 ** (e.angleDelta().y() / 120.0)
        s = self.transform().m11() * f
        if 0.25 <= s <= 2.5:
            self.user_view = True
            self._zooming = True  # cards draw their last picture scaled until the wheel rests (CARDS)
            self._settle.start()
            self.scale(f, f)
            self._update_lod()
            self.refresh_visible(margin=False)

    def paintEvent(self, e):  # noqa: N802 - Qt's name
        # nodes a transform brought into view (fitInView, scale, a resize) are laid out before the scene paints,
        # never inside a card's paint
        self.refresh_visible(margin=not self._zooming)
        super().paintEvent(e)

    def _zoom_settled(self) -> None:
        """The wheel has rested SETTLE_MS: draw the cards sharp at the zoom they are shown at."""
        self._zooming = False
        if not self.isVisible():  # hidden (or being torn down) since: nothing to draw
            return
        self.refresh_visible()
        self.viewport().update()

    # -- network edits (node networks N2) --------------------------------------------------------------------
    def request(self, command: str, args: dict) -> None:
        """Ask the window to run a network edit command (it becomes one undo step)."""
        net = getattr(self, "current_net", None)
        if net is not None and command in ("paste_nodes", "set_network_box", "set_sticky_note") and (
                command == "paste_nodes" or "box" not in args and "note" not in args):
            args = {**args, "net": net}  # made on the level being viewed (node networks N3)
        self.editRequested.emit(command, args)

    def _insert_target(self) -> EdgeItem | None:
        """The wire under a single, unwired node being dragged, if the node can go onto it."""
        sel = self.selected_nodes()
        if len(sel) != 1:
            return None
        item = self.items_by_id[sel[0]]
        if item.edges:
            return None
        c = item.sceneBoundingRect().center()
        ins = {item.socket_type(n) for n in item.node["inputs"]}
        outs = {item.socket_type(n) for n in item.node["outputs"]}
        for edge in self.scene().items(c):  # the wires whose shape holds the point (the scene's index)
            if (isinstance(edge, EdgeItem) and edge.isVisible() and edge.type in ins
                    and edge.b.socket_type(edge.edge["in"]) in outs):
                return edge
        return None

    def _set_insert_hint(self, edge: EdgeItem | None) -> None:
        if edge is self._insert_hint:
            return
        for x in (self._insert_hint, edge):
            if x is not None:
                x.hint = x is edge
                x.update()
        self._insert_hint = edge

    LEAVE = 120.0  # editor units past its box's frame a node must be dropped to leave the box

    def _box_changes(self, moved: list[str]) -> dict:
        """After nodes were dragged: boxes they left, joined or stretched, as {box id: {rect, nodes}}."""
        out: dict = {}
        for k in moved:
            item = self.items_by_id[k]
            c = item.sceneBoundingRect().center()
            box = item.box
            if box is not None and not box.base.adjusted(-self.LEAVE, -self.LEAVE, self.LEAVE, self.LEAVE).contains(c):
                box.members.remove(item)  # dragged well out: it leaves the box
                item.box = None
                box.refit()
                out[box.id] = box
            elif box is not None:
                if not box.base.contains(item.sceneBoundingRect()):
                    box.base = box.frame()  # dragged to the edge: the box grows to hold it
                    out[box.id] = box
            else:
                inside = [b for b in self.boxes.values() if not b.folded and b.frame().contains(c)]
                if inside:  # dropped into a box: it joins the smallest one under it
                    b = min(inside, key=lambda b: b.frame().width() * b.frame().height())
                    b.members.append(item)
                    item.box = b
                    b.base = b.frame()
                    b.refit()
                    out[b.id] = b
        return {i: {"rect": D.to_graph_rect(b.base), "nodes": [m.node["id"] for m in b.members]}
                for i, b in out.items()}

    def box_moved(self, box: D.BoxItem) -> None:
        """A box was dragged: it and what it holds move in one step."""
        self.request("move_network_items", {"positions": {m.node["id"]: to_graph(m.pos()) for m in box.members},
                                            "boxes": {box.id: D.to_graph_rect(box.base)}})

    def rename_box(self, box: D.BoxItem) -> QLineEdit:
        """Type a box's name over its tab. Return keeps it, Esc does not."""
        self._end_typing(commit=False)
        r = self.mapFromScene(box.mapToScene(box.tab_rect())).boundingRect()
        ed = QLineEdit(self.viewport())
        ed.setObjectName("nodeBoxName")
        ed.setFrame(False)
        ed.setFont(L.font(_tokens(), max(12.0, 13 * self.transform().m11())))
        ed.setStyleSheet(f"background: {TOKENS.get('glass.textbed', L.NODE_TOKENS['nodecard.bottom'])}; color: {L.NODE_TOKENS['nodecard.value']};")
        ed.setGeometry(r.adjusted(0, 0, 120, 0))
        ed.setText(box.box["title"])
        ed.selectAll()
        ed.setProperty("box", box.id)
        ed.returnPressed.connect(lambda: self._end_typing(commit=True))
        ed.editingFinished.connect(lambda: self._end_typing(commit=False))
        ed.installEventFilter(self)
        self._typing = ed
        ed.show()
        ed.setFocus(Qt.OtherFocusReason)
        return ed

    CLIP_MIME = "application/x-orrun-nodes"

    def copy_selected(self) -> dict | None:
        """Ctrl+C: the selected nodes, their settings and the wires between them, on the system clipboard."""
        import json

        from PySide6.QtCore import QMimeData
        from PySide6.QtGui import QGuiApplication

        sel = self.selected_nodes()
        if not sel or self.clip_provider is None:
            self.message.emit("Select nodes to copy")
            return None
        try:
            clip = self.clip_provider(sel)
        except Exception as e:  # noqa: BLE001 - say why instead of copying nothing
            self.message.emit(f"Not copied: {e}")
            return None
        self._clip = clip
        text = json.dumps(clip)
        md = QMimeData()
        md.setData(self.CLIP_MIME, text.encode())
        md.setText(text)
        QGuiApplication.clipboard().setMimeData(md)
        _clear_clipboard_at_exit()
        self.message.emit(f"Copied {len(sel)} node{'s' if len(sel) > 1 else ''}")
        return clip

    def clipboard_nodes(self) -> dict | None:
        import json

        from PySide6.QtGui import QGuiApplication

        md = QGuiApplication.clipboard().mimeData()
        raw = None
        if md is not None and md.hasFormat(self.CLIP_MIME):
            raw = bytes(md.data(self.CLIP_MIME)).decode()
        elif md is not None and md.hasText():
            raw = md.text()
        try:
            clip = json.loads(raw) if raw else None
        except ValueError:
            clip = None
        if not (isinstance(clip, dict) and clip.get("kind") == "orrun-nodes"):
            clip = getattr(self, "_clip", None)  # a clipboard the system did not keep (no display server)
        return clip

    def paste(self, at: QPointF | None = None) -> bool:
        """Ctrl+V: the copied nodes, wired as they were, at the mouse."""
        clip = self.clipboard_nodes()
        if clip is None:
            self.message.emit("Nothing to paste: copy nodes first (Ctrl+C)")
            return False
        if at is None:
            at = self.mapToScene(self.mapFromGlobal(self.cursor().pos()))
        self.request("paste_nodes", {"clipboard": clip, "at": [round(v) for v in to_graph(at)]})
        return True

    def duplicate(self) -> bool:
        """Shift+D: copy and paste in one go, next to the originals."""
        clip = self.copy_selected()
        if clip is None:
            return False
        self.request("paste_nodes", {"clipboard": clip})
        return True

    def box_selection(self) -> bool:
        """Shift+O: a network box around the selected nodes, its name ready to type."""
        sel = self.selected_nodes()
        if not sel:
            self.message.emit("Select the nodes to put in a box")
            return False
        r = QRectF()
        for k in sel:
            r = r.united(self.items_by_id[k].sceneBoundingRect())
        r = r.adjusted(-D.FIT_PAD, -D.FIT_PAD, D.FIT_PAD, D.FIT_PAD)
        self._name_new_box = set(self.boxes)
        self.request("set_network_box", {"nodes": sel, "rect": D.to_graph_rect(r)})
        return True

    def add_note(self, at: QPointF | None = None) -> None:
        """Shift+P: a sticky note at the mouse, open for writing."""
        if at is None:
            at = self.mapToScene(self.mapFromGlobal(self.cursor().pos()))
        self._write_new_note = True
        self.request("set_sticky_note", {"text": "", "rect": D.to_graph_rect(QRectF(at.x(), at.y(), D.NOTE_W, 60))})

    def swap_menu(self, node_id: str | None = None) -> QMenu | None:
        """Shift+S: change the selected node's type, keeping its wires and the settings both types share."""
        node_id = node_id or (self.selected_nodes() or [None])[0]
        if node_id not in self.items_by_id:
            self.message.emit("Select a node to swap")
            return None
        return self.add_menu(self.items_by_id[node_id].pos(), place=False, title=f"Swap {node_id} for",
                             pick=lambda k: self.request("swap_node", {"node": node_id, "type": k}))

    def align(self, axis: str) -> dict:
        """Line the selected nodes up: "row" (same height as the leftmost) or "column" (under the topmost)."""
        items = [self.items_by_id[k] for k in self.selected_nodes()]
        if len(items) < 2:
            return {}
        if axis == "row":
            y = min(items, key=lambda i: i.pos().x()).pos().y()
            moved = {i.node["id"]: to_graph(QPointF(i.pos().x(), y)) for i in items}
        else:
            x = min(items, key=lambda i: i.pos().y()).pos().x()
            moved = {i.node["id"]: to_graph(QPointF(x, i.pos().y())) for i in items}
        for i in items:
            i.setPos(to_view(moved[i.node["id"]]))
        self.nodesMoved.emit(moved)
        return moved

    def tidy(self) -> dict:
        """Lay the graph on screen out again, or the selected nodes when several are: columns along the wires, one undo step
        (node_tidy.py). A box keeps its nodes: they are laid out inside it and it moves as one."""
        from . import node_tidy as T

        if self.asset_look is not None:
            self.message.emit("Inside an asset nothing changes until E opens it to edit")
            return {}
        sel = self.selected_nodes()
        ids = [k for k in (sel if len(sel) > 1 else self.items_by_id) if not self.items_by_id[k].node.get("rail")]
        if len(ids) < 2:
            return {}
        items = {k: self.items_by_id[k] for k in ids}

        def rect(i: NodeItem) -> T.Box:  # as tall as it is with its details shown, whatever the zoom is now
            near = L.layout(i.node, i.status, "near", _tokens(), i.ntype, room=0.0).h
            return i.pos().x(), i.pos().y(), max(L.W["near"], i.lay.w), max(near, i.lay.h)

        rects = {k: rect(i) for k, i in items.items()}
        def port(e) -> float:  # how far down the inputs the wire ends, so wires into one node don't cross at its door
            ins = list(items[e.edge["to"]].node["inputs"]) if e.edge["to"] in items else []
            return ins.index(e.edge["in"]) / len(ins) if e.edge.get("in") in ins else 0.0

        links = [(e.edge["from"], e.edge["to"], port(e)) for e in self.edges]
        unit = {k: k for k in ids}  # what a node moves with: itself, or its box
        shape = dict(rects)
        inside: dict[str, dict] = {}
        edge = D.FIT_PAD
        boxes = {f"box:{b.id}": b for b in self.boxes.values() if b.members and all(m.node["id"] in items for m in b.members)}
        for key, b in boxes.items():
            mine = {m.node["id"]: rects[m.node["id"]] for m in b.members}
            at = T.tidy(mine, links)
            for k in mine:
                unit[k] = key
                del shape[k]
            frame = b.sceneBoundingRect()
            if b.folded:
                shape[key] = (frame.x(), frame.y(), frame.width(), frame.height())
            else:
                w = max(at[k][0] + mine[k][2] for k in mine) - min(p[0] for p in at.values())
                h = max(at[k][1] + mine[k][3] for k in mine) - min(p[1] for p in at.values())
                shape[key] = (frame.x(), frame.y(), max(w + 2 * edge, b.tab_width()), h + 2 * edge + D.TAB_H)
            inside[key] = at
        outer = T.tidy(shape, [(unit[a], unit[b], at) for a, b, at in links if a in unit and b in unit])
        now = {k: outer[k] for k in ids if unit[k] == k}
        moved_boxes = {}
        for key, b in boxes.items():
            at = inside[key]
            x, y = outer[key][0] + edge, outer[key][1] + edge + D.TAB_H
            x0, y0 = min(p[0] for p in at.values()), min(p[1] for p in at.values())
            now |= {k: (p[0] - x0 + x, p[1] - y0 + y) for k, p in at.items()}
            size = shape[key] if not b.folded else (0.0, 0.0, b.base.width(), b.base.height())
            moved_boxes[b.id] = D.to_graph_rect(QRectF(outer[key][0], outer[key][1] + D.TAB_H, size[2], size[3] - (0 if b.folded else D.TAB_H)))
        positions = {k: to_graph(QPointF(*p)) for k, p in now.items()}
        dots = [[*(r[k] for k in ("from", "out", "to", "in")), []] for e in self.edges
                if e.dots and e.edge["from"] in now and e.edge["to"] in now and (r := e.edge.get("real", e.edge))]
        self.request("move_network_items", {"positions": positions, "boxes": moved_boxes, "dots": dots})
        return positions

    def delete_selected_decor(self) -> bool:
        """X / Delete on selected boxes, notes or reroute dots (their nodes stay). True if anything was."""
        done = False
        for b in [b for b in self.boxes.values() if b.isSelected()]:
            self.request("delete_network_box", {"box": b.id})
            done = True
        for n in [n for n in self.notes.values() if n.isSelected()]:
            self.request("delete_sticky_note", {"note": n.id})
            done = True
        for x in self.edges:
            if any(d.isSelected() for d in x.dots):
                x._request_dots([to_graph(d.pos()) for d in x.dots if not d.isSelected()])
                done = True
        return done

    def start_typing(self, item: NodeItem, param: str) -> QLineEdit:
        """Type a value into a near node's scrub field (a click without a drag). Return keeps it, Esc does not."""
        self._end_typing(commit=False)
        fr = next(f for n, _l, _r, f in item.lay.params if n == param)
        r = self.mapFromScene(item.mapToScene(fr)).boundingRect()
        spec = item.lay.specs.get(param, {})
        ed = QLineEdit(self.viewport())
        ed.setObjectName("nodeScrubEdit")
        ed.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ed.setFrame(False)
        ed.setFont(L.font(_tokens(), max(12.0, L.SIZES["field"] * self.transform().m11()), mono=True))
        ed.setStyleSheet(f"background: {TOKENS.get('glass.textbed', L.NODE_TOKENS['nodecard.bottom'])}; color: {L.NODE_TOKENS['nodecard.value']};")
        ed.setGeometry(r.adjusted(1, 1, -1, -1))
        ed.setText(L.param_text(float(item.node["params"].get(param, 0.0)), spec))
        ed.selectAll()
        ed.setProperty("node", item.node["id"])
        ed.setProperty("param", param)
        ed.returnPressed.connect(lambda: self._end_typing(commit=True))
        ed.editingFinished.connect(lambda: self._end_typing(commit=False))
        ed.installEventFilter(self)
        self._typing = ed
        ed.show()
        ed.setFocus(Qt.FocusReason.OtherFocusReason)
        return ed

    def _end_typing(self, commit: bool) -> None:
        ed, self._typing = self._typing, None
        if ed is None:
            return
        node, param = ed.property("node"), ed.property("param")
        text = ed.text().replace(",", ".")
        ed.blockSignals(True)
        ed.hide()
        ed.deleteLater()
        self.setFocus(Qt.FocusReason.OtherFocusReason)
        box = ed.property("box")
        if box is not None:  # a box's name (rename_box)
            if commit and box in self.boxes and ed.text() != self.boxes[box].box["title"]:
                self.request("set_network_box", {"box": box, "title": ed.text().strip()})
            return
        item = self.items_by_id.get(node)
        if not commit or item is None:
            return
        try:
            v = scrub_value(float(text), item.lay.specs.get(param, {}))
        except ValueError:
            self.message.emit(f"{text!r} is not a number")
            return
        if v != item.node["params"].get(param):
            item.look.scrub[param] = v
            item.update()
            self.paramChanged.emit(node, param, v)

    def eventFilter(self, obj, e) -> bool:
        if obj is self._typing and e.type() == QEvent.Type.KeyPress and e.key() == Qt.Key.Key_Escape:
            self._end_typing(commit=False)
            return True
        return super().eventFilter(obj, e)

    def _node_under_cursor(self) -> NodeItem | None:
        pt = self.mapToScene(self.mapFromGlobal(self.cursor().pos()))
        for item in self._nodes_at(pt, 1.0):
            if item.sceneBoundingRect().contains(pt) and item.shape().contains(item.mapFromScene(pt)):
                return item
        picked = self.selected_nodes()
        return self.items_by_id.get(picked[0]) if picked else None

    def show_info(self, node_id: str | None) -> dict | None:
        """The info card for a node (hold I), or None to hide it. Returns what the card shows."""
        if node_id is None or self.info_provider is None or node_id not in self.items_by_id:
            self._info = None
            self.viewport().update()
            return None
        try:
            info = self.info_provider(node_id)
        except Exception as e:  # noqa: BLE001 - say why instead of showing nothing
            info = {"node": node_id, "error": str(e), "counts": {}, "attributes": [], "groups": {}}
        self._info = (node_id, info)
        self.viewport().update()
        return info

    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key.Key_I and not e.isAutoRepeat():
            self.show_info(None)
            return
        super().keyReleaseEvent(e)

    # node networks N2: Ctrl+C / X / V, Shift+D duplicate, Shift+O box, Shift+P note, Shift+S swap
    EDIT_KEYS = {(Qt.Key_C, "ctrl"), (Qt.Key_X, "ctrl"), (Qt.Key_V, "ctrl"), (Qt.Key_D, "shift"),
                 (Qt.Key_O, "shift"), (Qt.Key_P, "shift"), (Qt.Key_S, "shift"), (Qt.Key_F, "ctrl"), (Qt.Key_L, "")}

    @staticmethod
    def _mod(e) -> str:
        m = e.modifiers() & ~Qt.KeypadModifier
        return {Qt.ControlModifier: "ctrl", Qt.ShiftModifier: "shift"}.get(m, "")

    def edit_key(self, key, mod: str) -> bool:
        """Run a network edit key. True if it was one."""
        if (key, mod) not in self.EDIT_KEYS:
            return False
        if self._typing is not None or any(n.text.hasFocus() for n in self.notes.values()):
            return False
        if key == Qt.Key_C:
            self.copy_selected()
        elif key == Qt.Key_X:
            sel = self.selected_nodes()
            if self.copy_selected() is not None:
                self.request("delete_nodes", {"nodes": sel})
        elif key == Qt.Key_V:
            self.paste()
        elif key == Qt.Key_D:
            self.duplicate()
        elif key == Qt.Key_O:
            self.box_selection()
        elif key == Qt.Key_P:
            self.add_note()
        elif key == Qt.Key_F:
            self.findRequested.emit()
        elif key == Qt.Key_L:
            self.tidy()
        elif key == Qt.Key_S:
            m = self.swap_menu()
            if m is not None:
                m.popup(self.cursor().pos())
        return True

    def _writing(self) -> bool:
        """A sticky note is open for writing: keys are its text, not the editor's shortcuts."""
        f = self.scene().focusItem()
        return f is not None and bool(getattr(f, "textInteractionFlags", lambda: 0)() & Qt.TextEditorInteraction)

    def keyPressEvent(self, e):
        if self._writing():
            if e.key() == Qt.Key.Key_Escape:
                self.setFocus(Qt.FocusReason.OtherFocusReason)
                self.scene().setFocusItem(None)  # Esc ends writing (the text is kept)
                return
            super().keyPressEvent(e)
            return
        if self.edit_key(e.key(), self._mod(e)):
            return
        k, mods = e.key(), e.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        if k in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not mods:
            self.dive()
            return
        if k == Qt.Key.Key_U and not mods:
            self.go_up()
            return
        if (k == Qt.Key.Key_C and mods == Qt.KeyboardModifier.ShiftModifier) or (k == Qt.Key.Key_G and mods == Qt.KeyboardModifier.ControlModifier):
            self.collapse_selected()
            return
        if k == Qt.Key.Key_F1:
            if self._help is not None:
                self.show_help(None)
            else:
                item = self._node_under_cursor()
                if self.show_help(item.node["id"] if item else None) is None and item is None:
                    self.message.emit("F1 over a node (or with one selected) shows its help card")
            return
        if k == Qt.Key.Key_Escape and self._help is not None:
            self.show_help(None)
            return
        if k == Qt.Key.Key_E and not mods and self.asset_look is not None:
            self.editAssetRequested.emit(self.asset_look["node"])
            return
        if self.asset_look is not None and k in (Qt.Key.Key_Q, Qt.Key.Key_W, Qt.Key.Key_R, Qt.Key.Key_Tab, Qt.Key.Key_P):
            self.message.emit("Inside an asset nothing changes until E opens it to edit")
            return
        if e.key() == Qt.Key.Key_I and not e.modifiers():
            if not e.isAutoRepeat():
                item = self._node_under_cursor()
                self.show_info(item.node["id"] if item else None)
                if item is None:
                    self.message.emit("Hold I over a node (or with one selected) to see what it made")
            return
        if e.key() == Qt.Key.Key_P and not e.modifiers():
            item = self._node_under_cursor()
            if item is not None:
                self.toggle_preview(item.node["id"])
            return
        # frame all: Blender's Home, Houdini's H, and A (judges 12-13 tried it); F with nothing selected
        if e.key() == Qt.Key.Key_Home or (e.key() in (Qt.Key.Key_A, Qt.Key.Key_H) and not e.modifiers()) or (
                e.key() == Qt.Key.Key_F and not self.selected_nodes()):
            self.user_view = False
            self.frame_all(whole=True)
        elif e.key() == Qt.Key.Key_F:
            self.user_view = True
            self.frame_selected()
        elif e.key() in (Qt.Key.Key_Q, Qt.Key.Key_W, Qt.Key.Key_R) and not e.modifiers() and self.selected_nodes():
            flag = {Qt.Key.Key_Q: "bypass", Qt.Key.Key_W: "template", Qt.Key.Key_R: "display"}[e.key()]
            for k in self.selected_nodes()[:1] if flag == "display" else self.selected_nodes():
                self.flagToggled.emit(k, flag)
        elif e.key() == Qt.Key.Key_Tab or (e.key() == Qt.Key.Key_A and e.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            self.add_menu(self.mapToScene(self.mapFromGlobal(self.cursor().pos()))).popup(self.cursor().pos())
        else:
            super().keyPressEvent(e)

    def event(self, e):
        if e.type() == QEvent.ShortcutOverride and self._writing():
            e.accept()  # writing a note: every key is text
            return True
        # the window's W (select tool) shortcut must not steal the editor's flag keys while nodes are selected
        if (e.type() == QEvent.Type.ShortcutOverride and e.key() in (Qt.Key.Key_Q, Qt.Key.Key_W, Qt.Key.Key_R)
                and not e.modifiers() and self.selected_nodes()):
            e.accept()
            return True
        elif (e.type() == QEvent.Type.ShortcutOverride and e.key() in (Qt.Key.Key_F, Qt.Key.Key_Home, Qt.Key.Key_A, Qt.Key.Key_H,
                                                                     Qt.Key.Key_I, Qt.Key.Key_P, Qt.Key.Key_U,
                                                                     Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_F1)
              and not (e.modifiers() & ~Qt.KeyboardModifier.KeypadModifier)):
            e.accept()  # F and Home frame the graph here, not the shot; U goes up a level (N3)
        elif e.type() == QEvent.Type.ShortcutOverride and (
                (e.key() == Qt.Key.Key_C and e.modifiers() == Qt.KeyboardModifier.ShiftModifier)
                or (e.key() == Qt.Key.Key_G and e.modifiers() == Qt.KeyboardModifier.ControlModifier)
                or (e.key() == Qt.Key.Key_E and not e.modifiers() and self.asset_look is not None)
                or (e.key() == Qt.Key.Key_Escape and self._help is not None)):
            e.accept()  # make a subnet, edit the asset you are in, close the help card
        elif e.type() == QEvent.ShortcutOverride and (e.key(), self._mod(e)) in self.EDIT_KEYS:
            e.accept()  # copy, paste, duplicate, box, note and swap act on the graph here
        return super().event(e)

    def focusNextPrevChild(self, _next: bool) -> bool:
        return False  # Tab opens the add menu instead of moving focus

    def free_spot(self, at: QPointF) -> QPointF:
        """``at``, moved down past any node it would land on (judges, round 9: new nodes hid old ones)."""
        first = next(iter(self.items_by_id.values()), None)
        size = first.sceneBoundingRect().adjusted(-12, -12, 12, 12).size() if first is not None else None
        p = QPointF(at)
        for _ in range(50):
            here = QRectF(p, size) if size is not None else QRectF(p, p)
            # the nodes there, from the scene's index (not every node), first in graph order
            hits = [(self._order.get(it.node["id"], 0), b) for it in self.scene().items(
                here.adjusted(-13, -13, 13, 13), BOUNDS) if isinstance(it, NodeItem)
                for b in (it.sceneBoundingRect().adjusted(-12, -12, 12, 12),) if b.intersects(here)]
            if not hits:
                return p
            p = QPointF(p.x(), min(hits, key=lambda h: h[0])[1].bottom() + 1)
        return p

    def add_menu(self, at: QPointF | None = None, *, kind: str | None = None, pick=None, place: bool = True,
                 title: str | None = None) -> QMenu:
        """Every node type, grouped by what it does. The new node lands at ``at`` (editor coordinates).
        ``kind``: only nodes with an input of that type (a wire dropped on empty space). ``pick``: what choosing a
        type does instead of adding it (swap). ``place`` False keeps ``at`` as it is."""
        if at is None:
            at = self.mapToScene(self.viewport().rect().center())
        sel = self.selected_nodes() if pick is None else []
        if place and len(sel) == 1 and sel[0] in self.items_by_id:  # Houdini: the new node goes under the selected one
            r = self.items_by_id[sel[0]].sceneBoundingRect()
            at = QPointF(r.left(), r.bottom() + 40)
        if place:
            at = self.free_spot(at)
        pos = [round(v) for v in to_graph(at)]
        m = QMenu(self)
        if title:  # a disabled row, not a section: a styled QMenu draws no section text
            m.addAction(title).setEnabled(False)
        if sel:
            m.addSection("Selection")
            n = len(sel)
            m.addAction("Copy  (Ctrl+C)", self.copy_selected)
            m.addAction("Duplicate  (Shift+D)", self.duplicate)
            m.addAction(f"Network Box around {n} node{'s' if n > 1 else ''}  (Shift+O)", self.box_selection)
            if n == 1:
                m.addAction("Swap for…  (Shift+S)", lambda: (lambda sm: sm and sm.popup(self.cursor().pos()))(
                    self.swap_menu(sel[0])))
            if n > 1:
                m.addAction("Arrange Selected   L", self.tidy)
                m.addAction("Align in a Row", lambda: self.align("row"))
                m.addAction("Align in a Column", lambda: self.align("column"))
            a = m.addAction(f"Package {n} node{'s' if n > 1 else ''} as an Asset…",
                            lambda: self.assetRequested.emit(list(sel)))
            a.setToolTip("One reusable node with its own parameters, saved to the asset library")
            if n == 1 and str(self.items_by_id[sel[0]].node.get("type", "")).startswith("asset."):
                m.addAction("Unpack Asset", lambda: self.unpackRequested.emit(sel[0]))
                m.addAction("Edit Asset in Place", lambda: self.editAssetRequested.emit(sel[0]))
            m.addAction("Collapse into Subnet   Shift+C", self.collapse_selected)
            if len(sel) == 1 and self.items_by_id[sel[0]].node.get("subnet"):
                m.addAction("Go Inside   Enter", lambda: self.enter(sel[0]))
                m.addAction("Unpack Subnet", lambda: self.unpackSubnetRequested.emit(sel[0]))
        if pick is None and kind is None:
            m.addSection("Network")
            m.addAction("Paste  (Ctrl+V)", lambda: self.paste(at)).setEnabled(self.clipboard_nodes() is not None)
            m.addAction("Sticky Note  (Shift+P)", lambda: self.add_note(at))
            m.addAction("Find Node…   Ctrl+F", self.findRequested.emit)
            if not sel or len(sel) == 1:
                m.addAction("Arrange Nodes   L", self.tidy)
        extras = [a for a in m.actions() if a.text() != title]  # selection and network rows hide while typing
        types = self.node_types or {"rigid_box": {"label": "Rigid Box", "category": "source"},
                                    "fluid_block": {"label": "Fluid Block", "category": "source"}}
        if kind is not None:  # a wire dropped on empty space: only nodes that take it
            m.addAction(f"Nodes that take {WIRE_HELP.get(kind, kind)}").setEnabled(False)
            types = {k: t for k, t in types.items() if any(i.get("type") == kind for i in t.get("inputs", ()))}
        chosen = pick if pick is not None else (lambda k: self.addRequested.emit(k, pos))
        # Houdini's Tab menu: type to filter every node at once; otherwise browse a submenu per category
        from PySide6.QtWidgets import QLineEdit, QWidgetAction

        search = QLineEdit(m)
        search.setPlaceholderText("Type to find a node…")
        search.setClearButtonEnabled(True)
        search.setObjectName("nodeSearch")
        wa = QWidgetAction(m)
        wa.setDefaultWidget(search)
        m.addAction(wa)
        m.search = search
        groups, hits = [], []
        for category, cat in (("source", "Objects"), ("modify", "Modify"), ("geometry", "Geometry"),
                                ("attribute", "Attributes and groups"), ("curve", "Curves and edges"), ("copies", "Copies"),
                                ("value", "Values and maths"), ("texture", "Textures"), ("nearby", "Look at geometry"),
                                ("camera", "Cameras"), ("scene", "Scene info, bones and sound"), ("text", "Text"), ("function", "Functions, lists and bundles"),
                                ("material", "Materials"), ("skin", "Skin and peoples"), ("hair", "Hair and fur"),
                                ("field", "Fields (hard surface)"), ("paint", "Paint"), ("terrain", "Terrain"), ("village", "Villages and buildings"),
                                ("asset", "Subnets and assets"),
                                ("simulation", "Loops and simulation"), ("particles", "Particles and forces"),
                                ("gas", "Gas"), ("effects", "Energy and light effects"), ("windows", "Windows in the scene"), ("solver", "Solvers"), ("output", "Output")):
            group = [(k, t) for k, t in types.items() if menu_of(k, t["category"]) == category]
            if category == "simulation" and kind is None and pick is None:
                # a zone is its start and end added together (N4); the start and end alone are not listed
                group = [(f"__zone_{z}__", {"label": f"{label} Zone", "category": "simulation", "help": ZONE_HELP[z]})
                         for z, (_b, _e, label) in Z.KINDS.items()] + group
            if category == "asset":  # an empty subnet to build in (N3); Shift+C makes one from a selection
                group = [("__subnet__", {"label": "Subnet", "category": "asset",
                                         "help": "An empty network of its own: Enter goes in, U comes back up"}),
                         *group]
            if not group:
                continue
            sub = m.addMenu(f"{cat}   {len(group)}")
            sub.setToolTipsVisible(True)
            groups.append(sub.menuAction())
            for k, t in group:
                a = sub.addAction(t["label"], lambda k=k: chosen(k))
                a.setToolTip(t.get("help", ""))
                hit = m.addAction(f"{t['label']}   ·  {cat}", lambda k=k: chosen(k))
                hit.setToolTip(t.get("help", ""))
                hit.setVisible(False)
                hits.append((hit, f"{t['label']} {k} {cat}".lower()))

        none = m.addAction("")  # typed but nothing matched: say so, so an empty list never looks like loading
        none.setEnabled(False)
        none.setVisible(False)

        def filter_(text: str) -> None:
            words = text.lower().split()
            for g in (*groups, *extras):
                g.setVisible(not words)
            shown = [h for h, key in hits if words and all(wd in key for wd in words)]
            for h, _ in hits:
                h.setVisible(h in shown)
            none.setText(f"No node matches “{text.strip()}”")
            none.setVisible(bool(words) and not shown)
            m.adjustSize()
            for h, _ in hits:  # Return takes the first row: it is marked, the search keeps the keys
                f = h.font()
                f.setBold(bool(shown) and h is shown[0])
                h.setFont(f)
                h.setText(h.text().removesuffix("   ↵") + ("   ↵" if shown and h is shown[0] else ""))

        def pick_first() -> None:
            first = next((h for h, _ in hits if h.isVisible()), None)
            if first is not None:
                m.close()
                first.trigger()

        search.textChanged.connect(filter_)
        search.returnPressed.connect(pick_first)
        m.aboutToShow.connect(lambda: QTimer.singleShot(0, search, search.setFocus))
        m.setToolTipsVisible(True)
        return m


def _canvas_colour():
    """node.canvas as a QColor (it may carry alpha: the Stage drawers frost the shot behind it)."""
    from .stage.glass import colour

    return colour(TOKENS["node.canvas"])


def _grid_brush():
    """The canvas with one grid dot per GRID units, as a tile: the view fills with it in one call."""
    from PySide6.QtGui import QBrush

    tile = QPixmap(GRID, GRID)
    tile.fill(_canvas_colour())
    p = QPainter(tile)
    c = QColor(TOKENS["node.grid"])
    for x, y in ((0, 0), (GRID, 0), (0, GRID), (GRID, GRID)):  # the 2-unit dot on the corner, cut by the tile edges
        p.fillRect(QRectF(x - 1, y - 1, 2, 2), c)
    p.end()
    return QBrush(tile)


_CLIPBOARD_HOOKED = []


def _clear_clipboard_at_exit() -> None:
    """The clipboard keeps the QMimeData that Python made for copied nodes. Qt deletes it in its own exit handler,
    after Python has shut down, and PySide's wrapper then crashes the process (seen as a segfault at the end of a
    long UI monkey run). Clearing the clipboard while Python still runs lets Qt delete it in time."""
    if _CLIPBOARD_HOOKED:
        return
    import atexit

    def clear():
        from PySide6.QtGui import QGuiApplication

        if QGuiApplication.instance() is not None:
            QGuiApplication.clipboard().clear()

    atexit.register(clear)
    _CLIPBOARD_HOOKED.append(clear)
