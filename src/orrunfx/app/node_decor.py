# SPDX-License-Identifier: GPL-3.0-or-later
"""Network boxes, sticky notes and reroute dots in the node editor (node networks N2; the data and its commands
are core/network_edit.py and core/network_commands.py).

The look follows the approved node-graph mockups (judges/2026-12-14/node-graph): a box is a faint frame with
its name in a tab above the top-left corner ("WALL  model · 4 nodes"), a note is a parchment card tipped a
little, a dot is a small disc in the wire's colour. Items only draw and report: every change goes back through
``NodeView.request`` as a command, like the rest of the editor.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QGraphicsItem, QGraphicsTextItem

from ..core.network_edit import visible
from ..render import node_look as L

DECOR_TOKENS = {
    "box.edge": "rgba(235, 245, 255, 0.12)", "box.fill": "rgba(120, 160, 200, 0.035)",
    "box.tab": "rgba(120, 160, 200, 0.08)", "box.title": "#b6c6cf", "box.count": "#9bb0bc",
    "box.bar": "#0e151d",  # a folded box's body
    "note.paper": "#e9dfb8", "note.amber": "#f2cf94", "note.cyan": "#c4e3ec", "note.grey": "#cfd5da",
    "note.text": "#1b1f22", "note.shadow": "rgba(0, 0, 0, 0.50)",
    "dot.edge": "rgba(0, 0, 0, 0.75)",
}  # fmt: skip
# box colours (core/network_edit.BOX_COLOURS) -> the token that tints the frame and the name
BOX_TINT = {"none": "box.title", "geometry": "wire.geometry", "objects": "wire.objects", "solver": "wire.solver",
            "field": "wire.field", "coupling": "wire.coupling", "amber": "nodecard.flag.mark",
            "red": "nodecard.error"}
# text that must stay readable (tests/app/test_node_decor.py): (text, background, ratio)
DECOR_CONTRAST = [("note.text", "note.paper", 7.0), ("note.text", "note.amber", 7.0), ("note.text", "note.cyan", 7.0),
                  ("note.text", "note.grey", 7.0), ("box.title", "nodecard.bottom", 4.5),
                  ("box.count", "nodecard.bottom", 4.5)]

TAB_H = 22.0  # the box's name tab, above its top edge
BAR_H = 34.0  # a folded box
EDGE = 8.0  # how far in from a box's border a press still grabs the box (inside that, it is the canvas)
GRIP = 12.0  # the resize corner of a box or note
NOTE_W = 220.0
NOTE_TILT = -1.2  # degrees, as in the mockup
DOT_R = 5.0
FIT_PAD = 24.0  # editor units between a box's nodes and its frame


def token(key: str) -> QColor:
    return L.colour({**L.NODE_TOKENS, **DECOR_TOKENS}, key)


def to_view_rect(r) -> QRectF:
    return QRectF(r[0] * L.SPREAD[0], r[1] * L.SPREAD[1], r[2] * L.SPREAD[0], r[3] * L.SPREAD[1])


def to_graph_rect(r: QRectF) -> list[float]:
    return [round(r.x() / L.SPREAD[0], 2), round(r.y() / L.SPREAD[1], 2), round(r.width() / L.SPREAD[0], 2),
            round(r.height() / L.SPREAD[1], 2)]


def path_through(points: list[QPointF], style: str) -> QPainterPath:
    """A wire through reroute dots. Curved wires leave and enter sockets level, as without dots, and pass each
    dot smoothly in the direction from the point before it to the one after (no loops when a dot sits behind);
    straight and angled wires go segment by segment."""
    if len(points) == 2 or style != "curved":
        path = L.wire_path(points[0], points[1], style)
        for a, b in zip(points[1:-1], points[2:], strict=True):
            path.connectPath(L.wire_path(a, b, style))
        return path
    n = len(points)
    tangents = []
    for i, pt in enumerate(points):
        if i in (0, n - 1):
            nb = points[1] if i == 0 else points[-2]
            dx = max(40.0, abs(nb.x() - pt.x()) * 0.5)
            tangents.append(QPointF(dx, 0))
        else:
            d = (points[i + 1] - points[i - 1]) * 0.25
            tangents.append(d)
    path = QPainterPath(points[0])
    for i in range(n - 1):
        a, b = points[i], points[i + 1]
        ta, tb = tangents[i], tangents[i + 1]
        if i == 0:
            ta = QPointF(min(ta.x(), max(40.0, abs(b.x() - a.x()) * 0.5)), 0)
        path.cubicTo(a + ta, b - tb, b)
    return path


def _label_font(size: float = 13.0, bold: bool = False):
    f = L.font(L.NODE_TOKENS, size, bold=bold)
    return f


# -- network boxes ---------------------------------------------------------------------------------------------
class BoxItem(QGraphicsItem):
    """A network box: drags the nodes it holds, folds to a bar (its wires then meet the bar), resizes from its
    corner, and is renamed by a double-click on its name."""

    def __init__(self, box: dict, view, members: list):
        super().__init__()
        self.box, self.view, self.members = box, view, members
        self.setZValue(-3)
        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsMovable | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
                      | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        self.setAcceptHoverEvents(True)
        self.base = to_view_rect(box["rect"])  # the stored frame; the drawn one also holds every member
        self._rect = QRectF()
        self._resizing: QPointF | None = None
        self._moving = False
        for m in members:
            m.box = self
            m.setVisible(not self.folded)
        self.setToolTip(f"Network box{': ' + box['title'] if box['title'] else ''}. Drag its name to move what it "
                        "holds, double-click the name to rename, ▸ folds it")
        self.refit()

    @property
    def folded(self) -> bool:
        return bool(self.box.get("folded"))

    @property
    def id(self) -> str:
        return self.box["id"]

    def frame(self) -> QRectF:
        """The frame in scene units: the stored rect grown to hold every member as it is drawn now."""
        r = QRectF(self.base)
        for m in self.members:
            r = r.united(m.sceneBoundingRect().adjusted(-FIT_PAD + 6, -FIT_PAD + 6, FIT_PAD - 6, FIT_PAD - 6))
        return r

    def refit(self) -> None:
        if self._moving:
            return
        r = self.frame()
        if self.folded:
            r = QRectF(r.topLeft(), QPointF(r.left() + max(self.tab_width() + 40, 240.0), r.top() + BAR_H))
        self.prepareGeometryChange()
        self._moving = True
        self.setPos(r.topLeft())
        self._moving = False
        self._rect = QRectF(0, 0, r.width(), r.height())
        self.update()

    def tab_text(self) -> tuple[str, str]:
        n = len(self.members)
        return (self.box["title"] or "Box").upper(), f"{n} node{'s' if n != 1 else ''}"

    def tab_width(self) -> float:
        title, count = self.tab_text()
        fm, fs = QFontMetricsF(_label_font(13)), QFontMetricsF(_label_font(12))
        return fm.horizontalAdvance(title) + len(title) * 1.6 + 8 + fs.horizontalAdvance(count) + 16 + 20

    def tab_rect(self) -> QRectF:
        return QRectF(0, -TAB_H, self.tab_width(), TAB_H)

    def fold_rect(self) -> QRectF:
        t = self.tab_rect()
        return QRectF(t.right() - 20, t.top(), 20, TAB_H)

    def grip_rect(self) -> QRectF:
        return QRectF(self._rect.right() - GRIP, self._rect.bottom() - GRIP, GRIP, GRIP)

    def boundingRect(self) -> QRectF:
        return self._rect.united(self.tab_rect()).adjusted(-2, -2, 2, 2)

    def shape(self) -> QPainterPath:
        """The tab, the border band and the grip: a press inside the frame belongs to the canvas (rubber band)."""
        p = QPainterPath()
        p.addRect(self.tab_rect())
        if self.folded:
            p.addRect(self._rect)
            return p
        outer, inner = QPainterPath(), QPainterPath()
        outer.addRect(self._rect)
        inner.addRect(self._rect.adjusted(EDGE, EDGE, -EDGE, -EDGE))
        return p.united(outer.subtracted(inner))

    def tint(self) -> QColor:
        return token(BOX_TINT.get(self.box.get("colour", "none"), "box.title"))

    def paint(self, p: QPainter, option=None, widget=None):
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        tinted = self.box.get("colour", "none") != "none"
        edge = QColor(self.tint()) if tinted else token("box.edge")
        if tinted:
            edge.setAlphaF(0.45)
        if self.isSelected():
            edge = token("nodecard.select")
        fill = QColor(self.tint()) if tinted else token("box.fill")
        if tinted:
            fill.setAlphaF(0.03)
        if self.folded:
            fill = token("box.bar")
        p.fillRect(self._rect, fill)
        p.setPen(QPen(edge, 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(self._rect.adjusted(0.5, 0.5, -0.5, -0.5))
        # the name tab
        t = self.tab_rect()
        p.fillRect(t, token("box.tab"))
        p.setPen(QPen(edge, 1))
        p.drawLine(t.topLeft() + QPointF(0.5, 0.5), t.topRight() + QPointF(-0.5, 0.5))
        p.drawLine(t.topLeft() + QPointF(0.5, 0.5), t.bottomLeft() + QPointF(0.5, 0))
        p.drawLine(t.topRight() + QPointF(-0.5, 0.5), t.bottomRight() + QPointF(-0.5, 0))
        title, count = self.tab_text()
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        f = _label_font(13)
        f.setLetterSpacing(f.SpacingType.AbsoluteSpacing, 1.6)
        p.setFont(f)
        p.setPen(self.tint() if tinted else token("box.title"))
        base = t.center().y() + QFontMetricsF(f).ascent() / 2 - 1
        p.drawText(QPointF(t.left() + 8, base), title)
        x = t.left() + 8 + QFontMetricsF(f).horizontalAdvance(title) + len(title) * 1.6 + 8
        p.setFont(_label_font(12))
        p.setPen(token("box.count"))
        p.drawText(QPointF(x, base), count)
        # fold chevron: ▸ folded, ▾ open
        c = self.fold_rect().center()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(token("box.count"))
        tri = ([QPointF(c.x() - 3, c.y() - 5), QPointF(c.x() + 4, c.y()), QPointF(c.x() - 3, c.y() + 5)]
               if self.folded else [QPointF(c.x() - 5, c.y() - 3), QPointF(c.x() + 5, c.y() - 3),
                                    QPointF(c.x(), c.y() + 4)])
        p.drawPolygon(tri)
        if self.folded:  # what it holds, said on the bar
            p.setFont(_label_font(12))
            p.setPen(token("box.count"))
            names = ", ".join(m.node["title"] for m in self.members[:4]) + (" …" if len(self.members) > 4 else "")
            p.drawText(self._rect.adjusted(10, 0, -10, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, names)
        else:  # the resize corner
            g = self.grip_rect()
            p.setPen(QPen(token("box.count"), 1))
            for k in (4, 8):
                p.drawLine(QPointF(g.right() - k, g.bottom() - 2), QPointF(g.right() - 2, g.bottom() - k))

    def port(self, is_input: bool) -> QPointF:
        """Where wires to hidden members meet a folded box."""
        x = self.scenePos().x() + (0.0 if is_input else self._rect.width())
        return QPointF(x, self.scenePos().y() + BAR_H / 2)

    # -- interaction ------------------------------------------------------------------------------------------
    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self.fold_rect().contains(e.pos()):
            self.view.request("set_network_box", {"box": self.id, "folded": not self.folded})
            e.accept()
            return
        if e.button() == Qt.MouseButton.LeftButton and not self.folded and self.grip_rect().contains(e.pos()):
            self._resizing = e.scenePos()
            e.accept()
            return
        self._start = QPointF(self.pos())
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._resizing is not None:
            r = self.frame()
            corner = e.scenePos()
            self.base = QRectF(r.topLeft(), QPointF(max(corner.x(), r.left() + 80), max(corner.y(), r.top() + 40)))
            self.refit()
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._resizing is not None:
            self._resizing = None
            self.view.request("move_network_items", {"boxes": {self.id: to_graph_rect(self.base)}})
            return
        super().mouseReleaseEvent(e)
        if (self.pos() - getattr(self, "_start", self.pos())).manhattanLength() > 0.5:
            self.view._box_dragged = self  # the view sends the move once the drag is over

    def mouseDoubleClickEvent(self, e):
        if self.tab_rect().contains(e.pos()):
            self.view.rename_box(self)
            return
        super().mouseDoubleClickEvent(e)

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionChange and not self._moving:
            d = value - self.pos()  # dragging the box drags what it holds
            self.base.translate(d)
            self._moving = True
            try:
                for m in self.members:
                    if not m.isSelected():  # selected members already move with the drag
                        m.moveBy(d.x(), d.y())
            finally:
                self._moving = False
        elif change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            for m in self.members:
                for e in m.edges:
                    e.update_path()
        return super().itemChange(change, value)


# -- sticky notes ----------------------------------------------------------------------------------------------
class NoteItem(QGraphicsItem):
    """A sticky note: double-click to write in it, drag to move, its corner to resize."""

    def __init__(self, note: dict, view):
        super().__init__()
        self.note, self.view = note, view
        self.setZValue(-0.5)
        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsMovable | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        r = to_view_rect(note["rect"])
        self.setPos(r.topLeft())
        self.w = max(r.width(), 120.0)
        self.min_h = r.height()
        self.setRotation(NOTE_TILT)
        self.text = QGraphicsTextItem(self)
        self.text.setDefaultTextColor(token("note.text"))
        self.text.setFont(_label_font(14, bold=True))
        self.text.setPos(10, 8)
        self.text.setTextWidth(self.w - 20)
        self.text.setPlainText(note["text"] or "")
        self.text.document().contentsChanged.connect(self._grow)
        self._resizing = False
        self.setToolTip("Sticky note: double-click to write, drag to move")
        self._grow()

    @property
    def id(self) -> str:
        return self.note["id"]

    @property
    def h(self) -> float:
        return max(self.min_h, self.text.boundingRect().height() + 16, 40.0)

    def _grow(self) -> None:
        self.prepareGeometryChange()
        self.update()

    def boundingRect(self) -> QRectF:
        return QRectF(-4, -4, self.w + 14, self.h + 16)

    def shape(self) -> QPainterPath:
        p = QPainterPath()
        p.addRect(QRectF(0, 0, self.w, self.h))
        return p

    def paint(self, p: QPainter, option=None, widget=None):
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(0, 0, self.w, self.h)
        p.fillRect(r.translated(0, 6).adjusted(2, 0, 2, 0), token("note.shadow"))
        p.fillRect(r, token(f"note.{self.note.get('colour', 'paper')}"))
        if self.isSelected():
            p.setPen(QPen(token("nodecard.select"), 1.5))
            p.drawRect(r.adjusted(-1, -1, 1, 1))
        if not self.note["text"] and not self.text.hasFocus() and not self.text.toPlainText():
            p.setFont(_label_font(13))
            c = token("note.text")
            c.setAlphaF(0.55)
            p.setPen(c)
            p.drawText(r.adjusted(10, 8, -10, -8), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, "Double-click to write")
        g = QRectF(self.w - GRIP, self.h - GRIP, GRIP, GRIP)
        c = token("note.text")
        c.setAlphaF(0.35)
        p.setPen(QPen(c, 1))
        for k in (4, 8):
            p.drawLine(QPointF(g.right() - k, g.bottom() - 2), QPointF(g.right() - 2, g.bottom() - k))

    def edit(self) -> None:
        self.text.setTextInteractionFlags(Qt.TextInteractionFlag.TextEditorInteraction)
        self.text.setFocus(Qt.FocusReason.MouseFocusReason)
        cur = self.text.textCursor()
        cur.movePosition(cur.MoveOperation.End)
        self.text.setTextCursor(cur)
        self.text.focusOutEvent = self._done_editing

    def _done_editing(self, e) -> None:
        QGraphicsTextItem.focusOutEvent(self.text, e)
        self.text.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        txt = self.text.toPlainText()
        if txt != self.note["text"]:
            self.view.request("set_sticky_note", {"note": self.id, "text": txt})

    def mouseDoubleClickEvent(self, e):
        self.edit()

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and QRectF(self.w - GRIP, self.h - GRIP, GRIP, GRIP).contains(e.pos()):
            self._resizing = True
            e.accept()
            return
        self._start = QPointF(self.pos())
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._resizing:
            self.prepareGeometryChange()
            self.w = max(120.0, e.pos().x())
            self.min_h = max(40.0, e.pos().y())
            self.text.setTextWidth(self.w - 20)
            self.update()
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._resizing:
            self._resizing = False
            self.view.request("move_network_items", {"notes": {self.id: self.graph_rect()}})
            return
        super().mouseReleaseEvent(e)
        if (self.pos() - getattr(self, "_start", self.pos())).manhattanLength() > 0.5:
            self.view.request("move_network_items", {"notes": {self.id: self.graph_rect()}})

    def graph_rect(self) -> list[float]:
        return to_graph_rect(QRectF(self.pos(), QPointF(self.pos().x() + self.w, self.pos().y() + self.min_h)))


# -- reroute dots ----------------------------------------------------------------------------------------------
class DotItem(QGraphicsItem):
    """A reroute dot on a wire: drag it to route the wire, double-click it to remove it."""

    def __init__(self, edge, index: int, at: QPointF):
        super().__init__()
        self.edge, self.index = edge, index
        self.setPos(at)
        self.setZValue(0.5)
        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsMovable | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
                      | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        self.setToolTip("Reroute dot: drag to route the wire, double-click to remove")

    def boundingRect(self) -> QRectF:
        return QRectF(-DOT_R - 3, -DOT_R - 3, 2 * DOT_R + 6, 2 * DOT_R + 6)

    def shape(self) -> QPainterPath:
        p = QPainterPath()
        p.addEllipse(QPointF(0, 0), DOT_R + 3, DOT_R + 3)
        return p

    def paint(self, p: QPainter, option=None, widget=None):
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        kind = self.edge.type
        c = token(f"wire.{kind}" if f"wire.{kind}" in L.NODE_TOKENS else "wire.other")
        p.setPen(QPen(token("nodecard.select") if self.isSelected() else token("dot.edge"), 1.5))
        p.setBrush(c)
        p.drawEllipse(QPointF(0, 0), DOT_R, DOT_R)

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            self.edge.update_path()
        return super().itemChange(change, value)

    def mouseDoubleClickEvent(self, e):
        self.edge.view_remove_dot(self.index)


def build(view, graph: dict) -> None:
    """Add the boxes, notes and dots of ``graph`` (describe_graph) to the view's scene, on the level shown."""
    net = getattr(view, "current_net", None)
    view.boxes, view.notes = {}, {}
    for b in visible(graph.get("boxes", ()), net):
        members = [view.items_by_id[k] for k in b["nodes"] if k in view.items_by_id]
        item = BoxItem(b, view, members)
        view.scene().addItem(item)
        view.boxes[b["id"]] = item
    for n in visible(graph.get("notes", ()), net):
        item = NoteItem(n, view)
        view.scene().addItem(item)
        view.notes[n["id"]] = item
    for e in view.edges:
        e.make_dots()
