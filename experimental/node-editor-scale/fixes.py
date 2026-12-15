# SPDX-License-Identifier: GPL-3.0-or-later
"""Candidate cheap fixes for the Qt node editor at scale, applied as patches so the bench can compare.

Each one keeps what the editor shows; only the cost changes:

- grid: the dot grid is one tiled pixmap brush, not a Python list of up to 40k QPointF per frame
- bounds: overflow() (the edge cues, every frame) reads a cached scene bounding rect, not itemsBoundingRect()
- fit_near: the near level's "free room below each node" uses x buckets, not an all-pairs scan
- press: a mouse press looks only at the items under the cursor (and the selection), not every node sorted
- lazy_lod: crossing a zoom level (and a click at near) lays out only the nodes on screen now; the rest are
  laid out as they scroll into view (bucketed "room below" for near)
- selected: selected_nodes() (read on every drag move) asks the scene for its selection, not every node
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QBrush, QColor, QPainter, QPixmap

import orrunfx.app.node_editor as NE
from orrunfx.render import node_look as L

BUCKET = 256.0


def _grid_brush() -> QBrush:
    tile = QPixmap(NE.GRID, NE.GRID)
    tile.fill(NE._canvas_colour())
    p = QPainter(tile)
    c = QColor(NE.TOKENS["node.grid"])
    p.fillRect(QRectF(-1, -1, 2, 2), c)  # the 2 px pen dot at (0, 0) ...
    p.fillRect(QRectF(NE.GRID - 1, -1, 2, 2), c)  # ... cut by the tile edges: draw its other quarters
    p.fillRect(QRectF(-1, NE.GRID - 1, 2, 2), c)
    p.fillRect(QRectF(NE.GRID - 1, NE.GRID - 1, 2, 2), c)
    p.end()
    return QBrush(tile)


def draw_background(self, p, rect):
    b = getattr(self, "_grid_brush", None)
    if b is None:
        b = self._grid_brush = _grid_brush()
    p.fillRect(rect, b)
    if self.zones:
        nodes = {k: it.node for k, it in self.items_by_id.items()}
        self._zone_hits = NE.NZ.paint(p, self.zones, self.items_by_id, self.status, nodes)


def items_rect(self) -> QRectF:
    r = getattr(self, "_items_rect", None)
    if r is None:
        r = self._items_rect = self.scene().itemsBoundingRect()
    return r


def overflow(self):
    items = items_rect(self)
    shown = self.mapToScene(self.viewport().rect()).boundingRect()
    if not self.items_by_id or shown.contains(items):
        return {"top": False, "bottom": False, "left": False, "right": False}
    return {"top": items.top() < shown.top() - 1, "bottom": items.bottom() > shown.bottom() + 1,
            "left": items.left() < shown.left() - 1, "right": items.right() > shown.right() + 1}


def fit_near(self) -> None:
    items = list(self.items_by_id.values())
    if self.lod != "near":
        for it in items:
            it.room = float("inf")
            it.setZValue(0)
            it.relayout()
        return
    base = {it: L.layout(it.node, it.status, "near", NE._tokens(), it.ntype, room=0.0).h for it in items}
    buckets: dict[int, list] = {}
    for o in items:  # each node in every bucket its width touches
        x, w = o.pos().x(), o.lay.w
        for b in range(int(x // BUCKET), int((x + w) // BUCKET) + 1):
            buckets.setdefault(b, []).append(o)
    for it in items:
        if it.isSelected():
            it.room = float("inf")
            it.setZValue(1)
        else:
            x0, x1, top = it.pos().x() - 12, it.pos().x() + it.lay.w + 12, it.pos().y() + base[it]
            y = it.pos().y() + 1
            best = None
            seen = set()
            for b in range(int(x0 // BUCKET), int(x1 // BUCKET) + 1):
                for o in buckets.get(b, ()):
                    if o is it or id(o) in seen:
                        continue
                    seen.add(id(o))
                    oy = o.pos().y()
                    if oy >= y and o.pos().x() < x1 and o.pos().x() + o.lay.w > x0 and (best is None or oy < best):
                        best = oy
            it.room = max(0.0, best - top - 16) if best is not None else float("inf")
            it.setZValue(0)
        it.relayout()


_orig_press = NE.NodeView.mousePressEvent
_orig_set_graph = NE.NodeView.set_graph


def press(self, e):
    sp = self.mapToScene(e.position().toPoint())
    under = {id(i) for i in self.scene().items(QRectF(sp - QPointF(40, 40), sp + QPointF(40, 40)))}
    full = self.items_by_id
    self.items_by_id = {k: i for k, i in full.items() if id(i) in under or i.isSelected()}
    try:
        _orig_press(self, e)
    finally:
        self.items_by_id = full


def set_graph(self, graph):
    self._items_rect = None
    _orig_set_graph(self, graph)


def item_change(self, change, value):
    if change == NE.QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged and self.scene() is not None:
        for v in self.scene().views():  # a node dragged past the cached bounds: measure them again (lazily)
            r = getattr(v, "_items_rect", None)
            if r is not None and not r.contains(self.sceneBoundingRect()):
                v._items_rect = None
    return _orig_item_change(self, change, value)


_orig_item_change = NE.NodeItem.itemChange


def selected_nodes(self) -> list[str]:
    return [i.node["id"] for i in self.scene().selectedItems() if isinstance(i, NE.NodeItem)]


MARGIN = 400.0  # editor units around the view also laid out (a stale node may be up to 60 px narrower)


def _buckets(self) -> dict:
    b: dict[int, list] = {}
    for o in self.items_by_id.values():
        x, w = o.pos().x(), NE.L.W["near"]
        for k in range(int(x // BUCKET), int((x + w) // BUCKET) + 1):
            b.setdefault(k, []).append(o)
    return b


def _room(self, it, buckets) -> float:
    base = L.layout(it.node, it.status, "near", NE._tokens(), it.ntype, room=0.0).h
    x0, x1, top = it.pos().x() - 12, it.pos().x() + it.lay.w + 12, it.pos().y() + base
    y, best, seen = it.pos().y() + 1, None, set()
    for k in range(int(x0 // BUCKET), int(x1 // BUCKET) + 1):
        for o in buckets.get(k, ()):
            if o is it or id(o) in seen:
                continue
            seen.add(id(o))
            oy = o.pos().y()
            if oy >= y and o.pos().x() < x1 and o.pos().x() + o.lay.w > x0 and (best is None or oy < best):
                best = oy
    return max(0.0, best - top - 16) if best is not None else float("inf")


def refresh_visible(self) -> None:
    stale = getattr(self, "_stale", None)
    if not stale:
        return
    r = self.mapToScene(self.viewport().rect()).boundingRect().adjusted(-MARGIN, -MARGIN, MARGIN, MARGIN)
    todo = [i for i in self.scene().items(r) if isinstance(i, NE.NodeItem) and id(i) in stale]
    if not todo:
        return
    buckets = None
    if self.lod == "near":
        buckets = getattr(self, "_buckets", None)
        if buckets is None:
            buckets = self._buckets = _buckets(self)
    for it in todo:
        stale.discard(id(it))
        if self.lod == "near":
            it.room = float("inf") if it.isSelected() else _room(self, it, buckets)
            it.setZValue(1 if it.isSelected() else 0)
        else:
            it.room = float("inf")
            it.setZValue(0)
        it.relayout()


def lazy_fit_near(self) -> None:
    self._buckets = None  # positions may have changed (a drag, a rebuild)
    self._stale = {id(i) for i in self.items_by_id.values()}
    refresh_visible(self)


_orig_scroll = NE.NodeView.scrollContentsBy
_orig_resize = NE.NodeView.resizeEvent


def scroll_contents_by(self, dx, dy):
    _orig_scroll(self, dx, dy)
    refresh_visible(self)


def resize_event(self, e):
    _orig_resize(self, e)
    refresh_visible(self)


def apply(which: set[str]) -> None:
    if "grid" in which:
        NE.NodeView.drawBackground = draw_background
    if "bounds" in which:
        NE.NodeView.overflow = overflow
        NE.NodeView.set_graph = set_graph
        NE.NodeItem.itemChange = item_change
    if "fit_near" in which:
        NE.NodeView._fit_near = fit_near
    if "press" in which:
        NE.NodeView.mousePressEvent = press
    if "lazy_lod" in which:
        NE.NodeView._fit_near = lazy_fit_near
        NE.NodeView.scrollContentsBy = scroll_contents_by
        NE.NodeView.resizeEvent = resize_event
    if "selected" in which:
        NE.NodeView.selected_nodes = selected_nodes


ALL = {"grid", "bounds", "fit_near", "press", "selected", "lazy_lod"}
