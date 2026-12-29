# SPDX-License-Identifier: GPL-3.0-or-later
"""Edit mode in the viewport (M1): Object / Edit / Sculpt / Rig modes, element selection on named features and
Blender's Edit Mode keys, on fields (docs/EDIT_MODE.md).

Tab enters Edit mode on the displayed field. 1 2 3 4 pick Vertex, Edge, Face or Part selection; a click selects,
a drag draws a box (W cycles box, lasso and paint), Alt clicks a loop, Ctrl+Alt a ring. G R S move, turn and scale
with X Y Z and typed numbers (metres, or 5mm and 5cm; degrees), Ctrl snaps; E extrudes, I insets, Ctrl+B bevels (wheel:
segments, C: profile), Ctrl+R loop cuts, G G slides a loop cut. Every confirmed tool is one op in the object's Field
Edit node (``fields.edit``), sent through the engine like any other edit, so it undoes and an agent sees it.

Selection, hover and the tools' previews are drawn on a see-through layer over the view (``EditOverlay``): elements
in Blender orange, filled over a dark keyline when selected, outlined when hovered (three states, never colour
alone). Picking is done on the screen from the named features' exact geometry, so hover is instant.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from .. import lengths
from ..core import scene_objects as SO
from ..fields.settle import settled
from .theme import TOKENS

MODES = ("object", "edit", "sculpt", "paint", "rig", "curve", "retopo", "land", "plant", "village", "crack", "parts")
MODE_WORDS = {"object": "Object", "edit": "Edit", "sculpt": "Sculpt", "paint": "Paint", "rig": "Rig", "curve": "Curve",
              "retopo": "Retopo", "land": "Land", "plant": "Plant", "village": "Village", "crack": "Crack", "parts": "Parts"}
DRAW_MODES = ("curve", "retopo", "paint", "land", "plant", "village", "crack", "parts")  # win.curve_mode, win.retopo_mode (draw_modes.py), win.paint_mode, win.land_mode, win.plant_mode, win.village_mode, win.crack_mode
NOT_READY: dict[str, str] = {}  # modes still being built (none now: Sculpt M3 and Rig R1 are live)
SELECT_KEYS = {Qt.Key.Key_1: "vertex", Qt.Key.Key_2: "edge", Qt.Key.Key_3: "face", Qt.Key.Key_4: "part"}
DRAG_TOOLS = ("box", "lasso", "paint")
PICK_PX = 12.0  # how near the cursor an edge or corner must be to be picked (px at 100 %; scales with the UI)
SNAP_TARGETS = ("increment", "vertex", "edge", "face")
PIVOTS = ("median", "individual", "cursor")
PROFILE_CYCLE = ("round", "chamfer", "smooth", "curve")
FALLOFF_CYCLE = ("smooth", "sphere", "root", "sharp", "linear", "constant")
MERGE_ITEMS = [("centre", "At Center"), ("first", "At First"), ("last", "At Last"), ("distance", "By Distance")]
# what the status says once an edit is in whose result can be hard to see
DONE_WORDS = {"dissolve": "Dissolved {what}: the faces around it now meet", "cage": "{what} is now a cage: pull its vertices, edges and faces"}
EDGE_ITEMS = [("bridge", "Bridge Faces"), ("slide", "Edge Slide"), ("crease", "Crease"), ("dissolve", "Dissolve")]
CAGE_TOOLS = ("cslide", "slide", "crease", "dissolve", "merge", "bridge", "spin")
FROM_MENU_REST = 0.15  # s without moving: the mouse has arrived from the menu
NEEDS_CAGE = "Needs a cage: use Mesh > Convert to Cage first"
EXTRUDE_ITEMS = [("extrude", "Extrude Region"), ("spin", "Spin"), ("cage", "Convert to Cage")]
VECTOR_MOVES = ("part", "edge", "corner")  # moved by a vector in the view plane; faces move along their normal
MM = 1000.0
NOT_LENGTHS = ("rotate", "scale", "spin", "slide", "cslide", "crease")  # tools whose typed number has another unit


def _n(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} vertices" if word == "vertex" else f"{n} {word}s"


def _col(key: str, alpha: float | None = None) -> QColor:
    from .stage.paint import colour

    c = QColor(colour(str(TOKENS[key])))
    if alpha is not None:
        c.setAlphaF(alpha)
    return c


@dataclass
class Shown:
    """A feature as Edit mode draws and picks it: world points (a closed loop for faces), middle and normal."""

    name: str
    kind: str
    owner: str
    pts: np.ndarray
    closed: bool
    centre: np.ndarray
    normal: np.ndarray | None
    visible: bool
    info: dict = field(default_factory=dict)
    holes: list = field(default_factory=list)  # a face the knife cut: the outlines of the pieces, which are faces of their own


def _ring(c, ax, rad, n=32) -> np.ndarray:
    a = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = a - (a @ ax) * ax
    u /= np.linalg.norm(u)
    v = np.cross(ax, u)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return c + rad * (np.outer(np.cos(t), u) + np.outer(np.sin(t), v))


def _cap_outline(r, shape: str, role: str) -> np.ndarray:
    """The outline of a knife piece's cap, world points."""
    from ..fields import features as F

    n = r.nodes[shape]
    R, t, s = F.frame(n)
    _, off = F.placement(r, shape)
    pl = np.asarray(n["points"], float)
    z = (0.5 if role == "+z" else -0.5) * float(n["depth"])
    return off + t + s * np.column_stack([pl, np.full(len(pl), z)]) @ R.T


def _knifed(r, feat) -> list[np.ndarray]:
    """What the knife cut out of a box's face: the outlines, on the face."""
    from ..fields import features as F

    out = []
    for k, n in r.nodes.items():
        if n["kind"] != "subtract" or not k.endswith("/rest") or n["children"][0] != feat.owner:
            continue
        piece, hole = k[: -len("/rest")], n["children"][1]
        if piece not in r.nodes or not F.prism(r.nodes[piece]):
            continue
        (Rh, th, _s), (_R, t, _s2) = F.frame(r.nodes[hole]), F.frame(r.nodes[feat.owner])
        if abs(float(Rh[:, 2] @ feat.normal)) < 0.999 or float((th - t) @ feat.normal) <= 0.0:
            continue  # it went into another face
        pts = _cap_outline(r, piece, "+z")
        out.append(pts + np.outer((feat.point - pts) @ feat.normal, feat.normal))
    return out


def _middle(pts: np.ndarray, holes: list, nrm: np.ndarray) -> np.ndarray:
    """The middle of a flat outline without its holes."""

    def part(q):
        a = 0.5 * np.cross(q[1:-1] - q[0], q[2:] - q[0]) @ nrm
        return abs(float(a.sum())), (a[:, None] * (q[0] + q[1:-1] + q[2:]) / 3.0).sum(0) * (1.0 if a.sum() >= 0 else -1.0)

    area, m = part(np.asarray(pts, float))
    for h in holes:
        a, c = part(np.asarray(h, float))
        area, m = area - a, m - c
    return m / area if area > 1e-12 else np.asarray(pts, float).mean(0)


def shown_of(r, feat) -> Shown:
    """The drawable geometry of a resolved feature."""
    from ..fields import features as F

    k = feat.kind
    if feat.info.get("cage"):  # a poly cage's features are drawn on its smooth surface
        if k == "face":
            return Shown(feat.name, k, feat.owner, feat.info["loop"], True, feat.point, feat.normal, True, feat.info)
        if k == "edge":
            return Shown(feat.name, k, feat.owner, feat.info["pts"], False, feat.point, feat.normal, True, feat.info)
        return Shown(feat.name, k, feat.owner, feat.point[None], False, feat.point, feat.normal, True, feat.info)
    if k == "face":
        if feat.info.get("flat") and "u" in feat.info:
            u, v, c = feat.info["u"], feat.info["v"], feat.point
            shape = r.nodes[feat.owner]
            role = feat.name.rpartition(".")[2]
            if shape["kind"] in ("cylinder", "cone"):
                pts = _ring(c, feat.normal, float(np.linalg.norm(u)))
            elif F.prism(shape) and role in ("+z", "-z"):  # a knife's piece: as it was drawn
                pts = _cap_outline(r, feat.owner, role)
            else:
                pts = np.array([c + u + v, c - u + v, c - u - v, c + u - v])
            holes = _knifed(r, feat) if shape["kind"] == "box" else []
            if role in ("+z", "-z") and F.prism(shape) or holes:
                c = _middle(pts, holes, feat.normal)
            return Shown(feat.name, k, feat.owner, pts, True, c, feat.normal, True, feat.info, holes)
        return Shown(feat.name, k, feat.owner, feat.point[None], False, feat.point, feat.normal, True, feat.info)
    if k == "edge":
        if feat.info.get("rim"):
            pts = _ring(feat.info["centre"], feat.info["axis"], feat.info["radius"])
            return Shown(feat.name, k, feat.owner, pts, True, feat.point, feat.normal, True, feat.info)
        E, d, s0, s1 = feat.info["E"], feat.info["d"], feat.info["s0"], feat.info["s1"]
        return Shown(feat.name, k, feat.owner, np.array([E + s0 * d, E + s1 * d]), False, feat.point, feat.normal,
                     True, feat.info)  # fmt: skip
    if k == "corner":
        return Shown(feat.name, k, feat.owner, feat.point[None], False, feat.point, feat.normal, True)
    lo, hi = (np.asarray(v, float) for v in r._node_bounds(feat.owner))
    pts = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    return Shown(feat.name, k, feat.owner, pts, False, feat.point, None, True, {"lo": lo, "hi": hi})


class EditOverlay(QWidget):
    """The see-through layer over the view: features, selection, hover, tool previews and the mode frame."""

    def __init__(self, viewport: QWidget, mode: "EditMode"):
        super().__init__(viewport)
        self.setObjectName("editOverlay")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.mode = mode
        self.hide()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        try:
            self.mode.view.paint_views(p, lambda: self.mode.paint(p, self.width(), self.height()))
        finally:
            p.end()


class PieMenu(QWidget):
    """A pie: up to eight choices round the cursor (Blender's pies). Click one, press its number, or Esc."""

    chosen = Signal(str)
    keeps_focus = True  # the view under it does not take the keys back while the mouse moves

    def __init__(self, parent: QWidget, title: str, items: list[tuple[str, str]], current: str | None = None):
        super().__init__(parent)
        self.setObjectName("editPie")
        self.title, self.items, self.current = title, items, current
        self.hot = -1
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.R = 92
        f = QFont(self.font())
        f.setPixelSize(max(12, int(TOKENS.get("size.sm", 14))))
        self.wide = max(132, *(QFontMetrics(f).horizontalAdvance(f"0  {word}") + 34 for _k, word in items))
        self.setFixedSize(int(2.6 * self.R) + self.wide + 8, 2 * self.R + 80)

    def popup(self, at: QPointF) -> None:
        par = self.parentWidget()
        if par is None:
            return
        x = int(min(max(at.x() - self.width() / 2, 0), par.width() - self.width()))
        y = int(min(max(at.y() - self.height() / 2, 0), par.height() - self.height()))
        self.move(x, y)
        self.show()
        self.raise_()
        self.setFocus()

    def _pos(self, i: int) -> QPointF:
        n = len(self.items)
        # Blender's order: left, right, bottom, top, then the corners
        angles = [180, 0, 270, 90, 135, 45, 225, 315][:n]
        a = math.radians(angles[i])
        return QPointF(self.width() / 2 + self.R * math.cos(a) * 1.3, self.height() / 2 - self.R * math.sin(a))

    def _rect(self, i: int) -> QRectF:
        c = self._pos(i)
        return QRectF(c.x() - self.wide / 2, c.y() - 16, self.wide, 32)

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        f = QFont(self.font())
        f.setPixelSize(max(12, int(TOKENS.get("size.sm", 14))))
        p.setFont(f)
        c = QPointF(self.width() / 2, self.height() / 2)
        p.setPen(QPen(_col("edit.keyline"), 6))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(c, 10, 10)
        p.setPen(QPen(_col("text"), 2))
        p.drawEllipse(c, 10, 10)
        tf = QFont(f)
        tf.setBold(True)
        p.setFont(tf)
        tr = QRectF(0, 4, self.width(), 20)
        tw = p.fontMetrics().horizontalAdvance(self.title) + 16
        p.fillRect(QRectF(c.x() - tw / 2, tr.top(), tw, tr.height()), _col("edit.keyline"))
        p.setPen(_col("text"))
        p.drawText(tr, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter, self.title)
        p.setFont(f)
        from .stage.paint import paint_button

        for i, (key, word) in enumerate(self.items):
            r = self._rect(i)
            outline = paint_button(p, r, 6.0, hover=i == self.hot, latched=key == self.current)
            if i == self.hot:  # keyboard and mouse aim: the amber focus ring (Gamma), inside the edge
                p.setPen(QPen(_col("focus.ring"), 2))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPath(outline)
            p.setPen(_col("text"))
            p.drawText(r.adjusted(18, 0, -4, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, f"{i + 1}  {word}")
        p.end()

    def mouseMoveEvent(self, e) -> None:
        hot = next((i for i in range(len(self.items)) if self._rect(i).contains(e.position())), -1)
        if hot != self.hot:
            self.hot = hot
            self.update()

    def mousePressEvent(self, e) -> None:
        i = next((i for i in range(len(self.items)) if self._rect(i).contains(e.position())), -1)
        self._done()
        if i >= 0 and e.button() == Qt.MouseButton.LeftButton:
            self.chosen.emit(self.items[i][0])

    def keyPressEvent(self, e) -> None:
        if e.key() == Qt.Key.Key_Escape:
            self._done()
            return
        k = e.key() - Qt.Key.Key_1
        if 0 <= k < len(self.items):
            self._done()
            self.chosen.emit(self.items[k][0])

    def _done(self) -> None:
        """Close, and hand the keyboard back to the view: left alone, Qt gives it to the next field (Find an object)."""
        par = self.parentWidget()
        if par is not None:
            par.setFocus(Qt.FocusReason.OtherFocusReason)
        self.close()

    def event(self, e) -> bool:
        if e.type() == QEvent.Type.ShortcutOverride:  # Esc and the numbers are the pie's while it is open, not the window's
            e.accept()
            return True
        return super().event(e)

    def focusOutEvent(self, e) -> None:
        if e.reason() not in (Qt.FocusReason.PopupFocusReason, Qt.FocusReason.ActiveWindowFocusReason):  # (the menu it came from has just closed)
            self.close()


@dataclass
class Modal:
    """A tool running from its key until a click, Return or Esc (Blender's modal operators)."""

    kind: str  # move | rotate | scale | extrude | inset | bevel | loopcut | slide | cslide | knife | crease | spin
    targets: list[str]
    start: QPointF
    cursor: QPointF
    axis: int | None = None  # 0 1 2: X Y Z constraint
    typed: str = ""
    value: Any = 0.0  # a float, or [x, y, z] for part moves, rotations and scales
    profile: str = "round"
    segments: int = 0
    shape: float = 0.5
    count: int = 1
    slide: float = 0.0
    outset: bool = False  # inset: outwards (O)
    stage: int = 0  # loop cut: 0 = choosing the edge and count, 1 = sliding
    hover_edge: str | None = None
    op_index: int | None = None  # slide: the loop cut op it changes
    pivot: np.ndarray | None = None
    path: list = field(default_factory=list)  # knife: [(name, t, world point)] clicked so far
    steps: int = 8  # spin
    spin_axis: np.ndarray | None = None
    face: str | None = None  # the field knife: the flat face it cuts (points land on its plane)
    plane: tuple | None = None  # (point, normal) of that face
    loose: float | None = None  # started from a menu: when the mouse last moved; what counts starts where it comes to rest
    at: np.ndarray | None = None  # knife: the world point under the cursor, where the next click lands
    closes: bool = False  # the field knife: the cursor is on the first point, so a click closes the loop and cuts
    region: np.ndarray | None = None  # the field knife: what it cuts out as drawn, outlined in the world
    refusal: str = ""  # ... or why it can't cut that


EDIT_NOTE = ("Edit mode · 1 2 3 4 vertex edge face part · G R S move rotate scale · E I Ctrl+B Ctrl+R extrude inset "
             "bevel loop cut · K knife · M merge · Ctrl+E edge · O proportional · Tab: Object mode")


KNIFE_NOTE = ("Knife · click along a flat face · the first point again closes a loop and cuts · Enter cuts an "
              "edge-to-edge line · Backspace: undo a point · Esc: cancel")

EDGE_RAIL_GAP = 3.0  # px each side of a selected edge to its thin orange rails (the edge itself stays visible)


def _offset_line(xy: np.ndarray, d: float, closed: bool) -> list[QPointF]:
    """A screen polyline moved ``d`` pixels sideways (mitred at the bends, capped at 3x so spikes stay short)."""
    q = np.asarray(xy, float)
    n = len(q)
    if n < 2:
        return [QPointF(float(a), float(b)) for a, b in q]
    seg = (np.roll(q, -1, 0) - q) if closed else np.diff(q, axis=0)
    nrm = np.stack([-seg[:, 1], seg[:, 0]], 1) / np.maximum(np.hypot(seg[:, 0], seg[:, 1]), 1e-9)[:, None]
    out = []
    for i in range(n):
        a = nrm[i - 1] if (closed or i > 0) else nrm[0]
        b = nrm[i] if (closed or i < len(nrm)) else nrm[-1]
        m = a + b
        m = m / max(float(np.hypot(*m)), 1e-9)
        k = min(3.0, 1.0 / max(float(m @ b), 1e-3))
        x, y = q[i] + d * k * m
        out.append(QPointF(float(x), float(y)))
    return out


class EditMode(QObject):
    """Edit mode's state and its keys and clicks; MainWindow owns one (``win.edit_mode``)."""

    changed = Signal()

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.mode = "object"
        self.select_mode = "face"
        self.selection: list[str] = []
        self.hover: str | None = None
        self.hidden: set[str] = set()
        self.xray = False
        self.overlays = {"features": True, "handles": True, "normals": False, "creases": True, "counts": True}
        self.drag_tool = "box"
        self.snap_target = "increment"
        self.snap_on = False
        self.pivot = "median"
        self.modal: Modal | None = None
        self.insert_at = -1  # Insert at N (op list): the next op goes here; -1 = at the end
        self.active_op: int | None = None  # the op the sidebar shows (the last one made or picked)
        self._shown: list[Shown] = []
        self._key = None
        self._drag = None  # (kind, press pos, points) of a box, lasso or paint drag
        self._press = None
        self._paint_r = 24.0
        self._last_ops: dict | None = None
        self._g_pressed_in_move = False
        self.overlay: EditOverlay | None = None
        self.pie: PieMenu | None = None
        self.eraser = False
        self.prop_on = False  # proportional editing (O): moves on a cage pull their neighbours along
        self.prop_curve = "smooth"
        self.prop_radius = 0.05  # metres

    # -- the viewport ----------------------------------------------------------------------------------------
    @property
    def view(self):
        return self.win.viewport

    def attach(self) -> None:
        """Hook into the window's viewport (called once it exists)."""
        self.overlay = EditOverlay(self.view, self)
        self.view.installEventFilter(self)
        prev = self.view.on_painted

        def painted(prev=prev):
            if prev is not None:
                prev()
            if self.mode == "edit" and self.overlay is not None:
                self.overlay.setGeometry(self.view.rect())
                self._repaint()

        self.view.on_painted = painted

    def _repaint(self) -> None:
        if self.overlay is not None:
            self.overlay.update()

    _noted = False
    _note_before = ""

    def node(self) -> str | None:
        """The field node Edit mode works on: the displayed one."""
        g = self.win.engine.scene.graph
        d = g.get("display")
        return d if d in g.get("nodes", {}) else None

    def field(self):
        n = self.node()
        if n is None:
            return None
        f = self.win.engine.field(n, frame=float(self.win.slider.value()))
        return None if f is None else settled(f)

    def edit_node(self) -> str | None:
        n = self.node()
        return self.win.engine.edit_step(n) if n else None

    def edit_report(self) -> list:
        """How each edit of the node went."""
        from ..fields import edit as ED

        en = self.edit_node()
        f = self.win.engine.field(en, frame=float(self.win.slider.value())) if en else None
        return (ED.report_of(f) if f is not None else None) or []

    def lengths_by(self, op: str) -> float:
        """What an edit's own number is multiplied by to read as a length in the scene: the object's scale."""
        n = self.node()
        return self.win.engine.edit_scale(n, float(self.win.slider.value())) if n and op in ("move", "extrude", "inset", "bevel") else 1.0

    # -- modes ----------------------------------------------------------------------------------------------
    def set_mode(self, mode: str) -> bool:
        if self.win.ops.moving:  # a copy that still follows the mouse stays where it is: the next click is the new mode's
            self.win.ops.finish()
        was, self.win.engine.own_space = self.win.engine.own_space, self._own_space(mode)
        ok, before = self._set_mode(mode), self.mode
        if not ok and not getattr(getattr(self.win, f"{before}_mode", None), "active", True) and before != "object":
            self.mode = "object"  # the mode it left is off already: its name stood in the header with no tools (testers, round ten)
            self._set_mode("object")
            was = self.win.engine.own_space = frozenset()  # and the object stands where what it hangs on puts it
            self.win._refresh_flags()
            self.win._refresh_handles()
        if not ok:
            self.win.engine.own_space = was
            return ok
        self.win._refresh_handles()
        if was != self.win.engine.own_space:
            self.win._refresh_flags()
            if self.win.engine.own_space:
                self.win.notice("It is attached or has constraints, so it is shown at its own place while you work on it. Tab puts it back", 6000)
        return ok

    def _own_space(self, mode: str) -> frozenset:
        """The object being modelled or rigged, when it hangs on another one or has constraints: brushes, points and bones
        work in its own place."""
        from ..core import attach as AT

        got = self.win.ops.current() if mode != "object" else None
        if got is None or not got[1] or got[0] not in AT.carried_names(self.win.engine.scene.graph):
            return frozenset()
        return frozenset([got[0]])

    def _set_mode(self, mode: str) -> bool:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        if mode != "object" and mode not in NOT_READY:
            self.win.cut_mode.cancel()  # a live cutter does not follow into another mode
            self.view.drop_plug_outline()  # nor what a plug would leave
        if mode in NOT_READY:
            self.win.notice(NOT_READY[mode], 5000)
            return False
        if mode == "edit" and self.field() is None:
            got = self.win.ops.current()
            who = f"{self.win.ops.label(got[0])} has nothing to edit" if got else "Nothing is selected to edit"
            self.win.notice(f"{who}: click a shape made of fields, then press Tab", 6000)
            return False
        sculpt = getattr(self.win, "sculpt_mode", None)  # Sculpt mode (M3) keeps its own state, like Rig mode
        if mode == "sculpt" and self.mode != "sculpt":
            st = getattr(self.win, "stage", None)
            if self._noted and st is not None:  # put Object mode's hint back first: Sculpt mode keeps its own
                st.set_note(self._note_before)
                self._noted = False
            if sculpt is None or not sculpt.enter():
                return False
        elif mode != "sculpt" and self.mode == "sculpt" and sculpt is not None:
            sculpt.leave()
        for dm in DRAW_MODES:  # Curve and Retopo mode keep their own state too
            m = getattr(self.win, f"{dm}_mode", None)
            if mode == dm and self.mode != dm:
                if m is None or not m.enter():
                    return False
            elif mode != dm and self.mode == dm and m is not None:
                m.leave()
        rig = getattr(self.win, "rig_mode", None)
        if mode == "rig" and self.mode != "rig":
            if rig is None or not rig.enter():
                return False
        elif mode != "rig" and self.mode == "rig" and rig is not None:
            rig.leave()
        self.cancel_modal()
        self.mode = mode
        if mode == "edit":
            ov = self.overlay
            if ov is not None:
                ov.setGeometry(self.view.rect())
                ov.show()
                ov.raise_()
            self._stack()
            self.view.setFocus()
            self.refresh()
            if self._shown:
                self.win.notice(f"Edit mode · {self.select_mode} select (1 2 3 4) · Tab back to Object mode", 4000)
            else:
                self.win.notice("Nothing to pick here yet: Edit mode can't pick the faces of a mirrored or repeated shape. "
                                "Edit the shape before the mirror or array", 8000)
        else:
            if self.overlay is not None:
                self.overlay.hide()
            self.hover = None
        self._sync_ui()
        self.changed.emit()
        return True

    def why_not(self, mode: str) -> str:
        """What has to be in the scene before a mode can start ("": nothing is missing)."""
        from . import land_draw as LD

        w = self.win
        have, words = {
            "land": (lambda: LD.targets(w.engine.scene.graph), "Needs ground to draw on: add a terrain, or a map of your own on the Terrain page"),
            "plant": (lambda: w.plant_mode.plants(), "Needs a tree: add one from the Library's Plants"),
            "village": (lambda: w.village_mode.layouts(), "Needs a village: add one from the Library's Villages and Buildings"),
            "crack": (lambda: w.crack_mode.solids(), "Needs something that can break: use Quick Effects > Rigid Bodies, or Simulate > Fracture"),
        }.get(mode, (lambda: True, ""))
        return "" if have() else words

    def toggle(self) -> None:
        self.set_mode("object" if self.mode == "edit" else "edit")

    def show_pie(self) -> None:
        """Ctrl+Tab: the mode pie at the mouse."""
        self.pie = PieMenu(self.view, "Mode", [(m, MODE_WORDS[m] + ("" if m not in NOT_READY else " (soon)"))
                                               for m in MODES], self.mode)  # fmt: skip
        self.pie.chosen.connect(self.set_mode)
        self._open_pie()

    def forget(self) -> None:
        """Another scene is open: what was picked, hidden or being changed belongs to the one before it."""
        if self.mode != "object":
            self.set_mode("object")
        self.selection, self.hidden, self.active_op, self.insert_at = [], set(), None, -1

    def set_select_mode(self, m: str) -> None:
        from ..fields.features import SELECT_MODES

        if m not in SELECT_MODES:
            raise ValueError(f"unknown select mode {m!r}")
        if m != self.select_mode:
            self.select_mode = m
            from ..fields.features import convert

            self.selection = convert(self.selection, self._sel_kind(), [s.name for s in self._features()])
        self._sync_ui()
        self._repaint()

    def _sel_kind(self) -> str:
        return {"vertex": "corner", "edge": "edge", "face": "face", "part": "part"}[self.select_mode]

    @staticmethod
    def _kind_of(name: str) -> str:
        from ..fields.features import kind_of

        return kind_of(name)

    def _stack(self) -> None:
        """The overlay sits right above the shot, under every panel."""
        if self.overlay is None:
            return
        self.overlay.lower()
        marks = getattr(getattr(self.win, "sel_layer", None), "marks", None)
        if marks is not None:
            marks.lower()

    # -- what is drawn and picked ----------------------------------------------------------------------------
    def refresh(self) -> None:
        """Rebuild the drawn features (after an edit, an undo, a frame change)."""
        self._key = None
        self._features()
        names = {s.name for s in self._shown}
        f = self.field()
        if f is not None:  # keep what is still there (a seam stays selected even though it isn't listed)
            from ..fields import features as F

            keep = []
            for s in self.selection:
                if s in names:
                    keep.append(s)
                    continue
                try:
                    F.resolve(f.recipe(), s)
                    keep.append(s)
                except Exception:  # noqa: BLE001 - gone
                    pass
            self.selection = keep
        self._sync_ui()
        if self.overlay is not None:
            self._repaint()

    def _features(self) -> list[Shown]:
        f = self.field()
        if f is None:
            self._shown = []
            return []
        key = (self.node(), f.key(), self.xray)
        if key == self._key:
            return self._shown
        from ..fields import features as F

        r = f.recipe()
        out, width = [], self._bevel_widths()
        for feat in F.all_features(r):
            vis = F.visible(r, feat) or feat.kind == "edge" and width.get(feat.name, 0.0) > 0  # a bevel took it: still there to pick
            if not vis and not self.xray and feat.kind != "part":
                continue
            try:
                s = shown_of(r, feat)
            except Exception:  # noqa: BLE001 - a feature that can't be drawn is still nameable
                continue
            s.visible = vis
            out.append(s)
        self._shown, self._key = out, key
        self._bevelled = self._bevel_lines(out, width)
        self._inset_faces(out, width)
        return out

    def _inset_faces(self, feats: list[Shown], width: dict[str, float]) -> None:
        """A face ends where the bevels of its edges begin, so that is what lights up when it is picked."""
        edges = {s.name: s.pts for s in feats if s.kind == "edge" and s.name in self._bevelled and width.get(s.name, 0.0) > 0}
        for s in feats:
            if s.kind != "face" or not s.closed or s.normal is None or len(s.pts) < 3:
                continue
            pts, was = np.asarray(s.pts, float).copy(), np.asarray(s.pts, float)
            for name, ends in edges.items():
                if s.name not in name.split("|"):
                    continue
                along = ends[1] - ends[0]
                along = along / max(float(np.linalg.norm(along)), 1e-12)
                into = np.cross(along, s.normal)
                into *= (-1.0 if (s.centre - ends[0]) @ into < 0 else 1.0) / max(float(np.linalg.norm(into)), 1e-12)
                on = np.linalg.norm(np.cross(was - ends[0], along), axis=1) < 1e-6
                pts[on] += width[name] * into
            s.pts = pts

    def behind(self) -> set[str]:
        """Edges and vertices the shape itself hides from the camera: neither drawn nor picked unless X-Ray is on, as in Blender."""
        f, feats = self.field(), self._features()
        if f is None or self.xray:
            return set()
        eye = np.asarray(self.view.camera.eye(), float)
        key = (self._key, eye.tobytes())
        if self._behind[0] == key:
            return self._behind[1]
        names, pts = [], []
        for s in feats:
            if s.kind == "corner":
                got = [s.pts[0]]
            elif s.kind == "edge":
                lines = self._bevelled.get(s.name) or [s.pts]
                got = [p for ln in lines for p in ((0.85 * ln[0] + 0.15 * ln[1], 0.5 * (ln[0] + ln[1]), 0.15 * ln[0] + 0.85 * ln[1]) if len(ln) == 2 else ln[1:-1:3])]  # (never its ends: a corner in view does not make the edge seen)
            else:
                continue
            names += [s.name] * len(got)
            pts += got
        gone: set[str] = set()
        if pts and len(pts) <= 6000:
            P = np.asarray(pts, float)
            lo, hi = f.recipe().bounds()
            size = float(np.linalg.norm(np.asarray(hi, float) - np.asarray(lo, float)))
            way = eye - P
            far = np.linalg.norm(way, axis=1, keepdims=True)
            steps = np.geomspace(0.01, 1.0, 20) * size
            Q = P[:, None] + (way / np.maximum(far, 1e-9))[:, None] * np.minimum(steps[None, :, None], far[:, None])
            inside = (np.asarray(f.recipe().distance(Q.reshape(-1, 3))).reshape(len(P), -1) < -1.5e-3 * size).any(1)
            seen = {n for n, hid in zip(names, inside, strict=True) if not hid}
            gone = set(names) - seen
        self._behind = (key, gone)
        return gone

    _behind: tuple = (None, set())

    def _bevel_widths(self) -> dict[str, float]:
        """How wide each edge that a bevel took away is bevelled."""
        width: dict[str, float] = {}
        graph, seen, left, by = self.win.engine.scene.graph, set(), [self.node()], self.lengths_by("bevel")
        while left:  # a cut made after the bevel comes later than the step that holds the bevel
            n = left.pop()
            if n is None or n in seen or n not in graph["nodes"]:
                continue
            seen.add(n)
            left += [link["from"] for link in graph["links"] if link["to"] == n]
            if graph["nodes"][n]["type"] != "field_edit":
                continue
            try:
                data = self.win.engine.field_edit_ops(n, frame=float(self.win.slider.value()))
            except Exception:  # noqa: BLE001 - a node mid-edit: the plain edges show
                continue
            fine = {r["index"] for r in data["report"] if r["status"] in ("ok", "moved")}
            for i, op in enumerate(data["ops"]):
                if op["op"] == "bevel" and i in fine and not isinstance(op.get("value"), list):
                    width |= dict.fromkeys((op["target"], *(op.get("with") or ())), by * float(op.get("value") or 0.0))
        return width

    def _bevel_lines(self, feats: list[Shown], width: dict[str, float]) -> dict[str, list[np.ndarray]]:
        """For each straight edge a bevel took away, the two lines where the bevel meets its faces."""
        self._bevel_ends = np.zeros((0, 3))
        faces = {s.name: s for s in feats if s.kind == "face"}
        cut = {s.name: s.pts for s in feats if s.kind == "edge" and width.get(s.name, 0.0) > 0 and not s.closed and len(s.pts) == 2}
        out = {}
        for name, ends in cut.items():
            two = [faces.get(f) for f in name.split("|")]
            sides = [(f, f.normal) for f in two if f is not None and f.normal is not None]
            if len(sides) < 2:
                continue
            along = ends[1] - ends[0]
            size = float(np.linalg.norm(along))
            if size <= 0:
                continue
            along = along / size
            lines = []
            for f, normal in sides:
                into = np.cross(along, normal)
                into = into / max(float(np.linalg.norm(into)), 1e-12)
                if (f.centre - ends[0]) @ into < 0:
                    into = -into
                pts = np.asarray(ends, float) + width[name] * into
                for k, way in ((0, along), (1, -along)):  # stops where the bevel of the face's next edge begins
                    for other, o in cut.items():
                        if other != name and f.name in other.split("|") and min(np.linalg.norm(o - ends[k], axis=1)) < 1e-6:
                            pts[k] = pts[k] + width[other] * way
                lines.append(pts)
            out[name] = lines
        self._bevel_ends = np.concatenate([cut[n] for n in out]) if out else np.zeros((0, 3))
        for s in feats:  # an edge that ran into one of them is that much shorter
            if s.kind != "edge" or s.name in out or s.closed or len(s.pts) != 2:
                continue
            pts, way = np.asarray(s.pts, float).copy(), s.pts[1] - s.pts[0]
            way = way / max(float(np.linalg.norm(way)), 1e-12)
            for k, d in ((0, way), (1, -way)):
                at = [width[n] for n in cut if n in out and np.linalg.norm(cut[n] - s.pts[k], axis=1).min() < 1e-6]
                pts[k] = pts[k] + max(at, default=0.0) * d
            if np.abs(pts - s.pts).max() > 0:
                out[s.name] = [pts]
        return out

    def _resolve_shown(self, name: str) -> Shown | None:
        s = next((x for x in self._shown if x.name == name), None)
        if s is not None:
            return s
        f = self.field()
        if f is None:
            return None
        from ..fields import features as F

        try:
            return shown_of(f.recipe(), F.resolve(f.recipe(), name))
        except Exception:  # noqa: BLE001
            return None

    def _project(self, pts: np.ndarray):
        v = self.view
        return v.project(pts)

    def _px(self) -> float:
        """Pick distance in logical pixels (Qt scales with the UI, so 200% needs nothing extra)."""
        return float(PICK_PX)

    def pickable(self) -> list[Shown]:
        kind = self._sel_kind()
        behind = self.behind() if kind in ("edge", "corner") else ()
        return [s for s in self._features() if s.kind == kind and s.owner not in self.hidden
                and s.name not in self.hidden and s.name not in behind]

    def _edge_near(self, pos: QPointF) -> str | None:
        """Over a face: that face's nearest edge, as Blender's loop cut takes it."""
        name = self.feature_at(pos, "face")
        if name is None:
            return None
        xy = (pos.x(), pos.y())
        near = [(_poly_dist(self._project(s.pts)[0], *xy, False), s.name) for s in self._features()
                if s.kind == "edge" and not s.closed and name in s.name.split("|") and s.owner not in self.hidden]
        return min(near)[1] if near else None

    def feature_at(self, pos: QPointF, kind: str | None = None) -> str | None:
        """The feature of the selection kind under the cursor, front-most first (screen space, exact geometry)."""
        kind = kind or self._sel_kind()
        x, y = pos.x(), pos.y()
        best = None
        behind = self.behind() if kind in ("edge", "corner") else ()
        for s in self._features():
            if s.kind != kind or s.owner in self.hidden or s.name in self.hidden or s.name in behind:
                continue
            xy, z = self._project(s.pts)
            if (z <= 0.01).any():
                continue
            if kind == "corner":
                d = math.hypot(xy[0, 0] - x, xy[0, 1] - y)
                score = (d, float(z[0])) if d <= self._px() else None
            elif kind == "edge":
                d = _poly_dist(xy, x, y, s.closed)
                score = (d, float(z.mean())) if d <= self._px() else None
            elif kind == "face":
                if s.closed and _inside(xy, x, y) and not any(_inside(self._project(h)[0], x, y) for h in s.holes):
                    score = (0.0, float(z.mean()))
                elif not s.closed:  # a curved face: near its middle
                    d = math.hypot(xy[0, 0] - x, xy[0, 1] - y)
                    score = (0.0, float(z[0])) if d < 40 else None
                else:
                    score = None
            else:  # part: inside its screen box
                lo, hi = xy.min(0), xy.max(0)
                score = (0.0, float(z.min())) if lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1] else None
            if score is None:
                continue
            front = 0 if (s.visible or self.xray) else 1
            key = (front, score[0] if kind in ("corner", "edge") else score[1], score[1])
            if best is None or key < best[0]:
                best = (key, s.name)
        if kind in ("face", "part") and best is not None:
            # the ray decides between faces that overlap on screen: the one the field says is in front
            hit = self._ray_pick(pos, kind)
            if hit is not None:
                return hit
        return None if best is None else best[1]

    def _ray_pick(self, pos: QPointF, kind: str) -> str | None:
        f = self.field()
        if f is None or self.xray:
            return None
        from ..fields import select as S
        from ..fields.model import FieldError

        o, d = self.view._ray(pos)
        try:
            feat = S.pick(f, o, d, {"face": "face", "part": "part"}[kind])
        except (FieldError, KeyError):
            return None
        return None if feat.owner in self.hidden or feat.name in self.hidden else feat.name

    # -- selecting -------------------------------------------------------------------------------------------
    def select(self, names: list[str], how: str = "set") -> None:
        cur = list(self.selection)
        if how == "set":
            cur = list(dict.fromkeys(names))
        elif how == "add":
            cur += [n for n in names if n not in cur]
        elif how == "remove":
            cur = [n for n in cur if n not in names]
        elif how == "toggle":
            for n in names:
                if n in cur:
                    cur.remove(n)
                else:
                    cur.append(n)
        self.selection = cur
        self.active_op = self._op_for_selection()
        self._sync_ui()
        self._repaint()

    def click(self, pos: QPointF, mods) -> None:
        name = self.feature_at(pos)
        if mods & Qt.KeyboardModifier.AltModifier:
            if name is None:
                name = self.feature_at(pos, "edge") if self._sel_kind() == "face" else None
            if name is None:
                return
            how = "ring" if mods & Qt.KeyboardModifier.ControlModifier else "loop"
            self._expand(name, how, add=bool(mods & Qt.KeyboardModifier.ShiftModifier))
            return
        if name is None:
            if not (mods & (Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.ControlModifier)):
                self.select([])
            return
        if self.eraser or mods & Qt.KeyboardModifier.ControlModifier:
            self.select([name], "remove")
        elif mods & Qt.KeyboardModifier.ShiftModifier:
            self.select([name], "toggle")
        else:
            self.select([name])

    def _expand(self, name: str, how: str, add: bool = False) -> None:
        f = self.field()
        if f is None:
            return
        from ..fields import select as S

        r = f.recipe()
        got = S.loop(r, name) if how == "loop" else S.ring(r, name)
        kind = self._sel_kind()
        if self._kind_of(name) == "edge" and kind == "face" and how == "loop":  # a face loop round that edge
            from ..fields import features as F

            shape = F.owners_of(name)[0]
            ax = ({0, 1, 2} - {"xyz".index(F.split(x)[1][1]) for x in name.split("|")
                               if F.split(x)[1] in F.BOX_FACES}).pop()  # fmt: skip
            got = [f"{shape}.{s}{'xyz'[i]}" for i in range(3) if i != ax for s in "+-"]
        got = [g for g in got if self._kind_of(g) == kind]
        self.select(got, "add" if add else "set")
        self.win.notice(f"{'Ring' if how == 'ring' else 'Loop'}: {len(got)} {self.select_mode}s", 2500)

    def drag_select(self, poly: list[QPointF], mods) -> None:
        """Box or lasso: every element of the selection kind whose points lie inside (all of a face's corners,
        an edge's midpoint, a part's middle). Shift adds, Ctrl takes away."""
        xy_poly = np.array([[p.x(), p.y()] for p in poly], float)
        got = []
        for s in self.pickable():
            if not s.visible and not self.xray:
                continue
            pts = s.pts if s.kind == "face" and s.closed else s.centre[None]
            xy, z = self._project(pts)
            if (z <= 0.01).any():
                continue
            if all(_inside(xy_poly, float(a), float(b)) for a, b in xy):
                got.append(s.name)
        how = "remove" if (mods & Qt.KeyboardModifier.ControlModifier or self.eraser) else ("add" if mods & Qt.KeyboardModifier.ShiftModifier else "set")
        self.select(got, how)

    def paint_select(self, pos: QPointF, remove: bool) -> None:
        got = []
        for s in self.pickable():
            if not s.visible and not self.xray:
                continue
            xy, z = self._project(s.centre[None])
            if z[0] > 0.01 and math.hypot(xy[0, 0] - pos.x(), xy[0, 1] - pos.y()) <= self._paint_r:
                got.append(s.name)
        if got:
            self.select(got, "remove" if remove else "add")

    def run_select(self, how: str, by: str = "normal") -> None:
        """grow, shrink, similar, linked or all, through the engine's field_select (the same answer an agent gets)."""
        n = self.node()
        if n is None:
            return
        if how == "all":
            kind = self._sel_kind()  # (the far side too)
            every = [s.name for s in self._features() if s.kind == kind and (s.visible or self.xray) and s.owner not in self.hidden and s.name not in self.hidden]
            self.select([] if every and set(self.selection) >= set(every) else every)
            return
        if not self.selection:
            self.win.notice("Select something first", 2500)
            return
        try:
            got = self.win.engine.field_select(n, list(self.selection), how, by=by,
                                               frame=float(self.win.slider.value()))["selection"]  # fmt: skip
        except Exception as e:  # noqa: BLE001 - CommandError: shown to the user
            self.win.notice(str(e), 5000)
            return
        got = [g for g in got if self._kind_of(g) == self._sel_kind() and g not in self.hidden]
        self.select(got)
        self.win.notice(f"{how.title()}: {len(got)} selected", 2500)

    def similar_menu(self) -> None:
        kind = self._sel_kind()
        items = [("normal", "Normal")] + ([("area", "Area")] if kind == "face" else []) + \
            ([("length", "Length")] if kind == "edge" else []) + [("owner", "Same Part"), ("kind", "Same Shape Type")]
        self.pie = PieMenu(self.view, "Select Similar", items)
        self.pie.chosen.connect(lambda by: self.run_select("similar", by))
        self._open_pie()

    def hide_selected(self, unselected: bool = False) -> None:
        if unselected:
            keep = set(self.selection)
            self.hidden |= {s.name for s in self.pickable() if s.name not in keep}
        else:
            self.hidden |= set(self.selection)
            self.selection = []
        self._sync_ui()
        self._repaint()
        self.win.notice(f"{len(self.hidden)} can't be picked now, so clicks go past them. Alt+H brings them back", 4000)

    def unhide(self) -> None:
        back = sorted(self.hidden)
        self.hidden = set()
        self.select([b for b in back if self._kind_of(b) == self._sel_kind()])

    def toggle_xray(self) -> None:
        self.xray = not self.xray
        self._key = None
        if hasattr(self.win, "set_shading"):
            try:
                self.win.set_shading("xray" if self.xray else "solid")
            except Exception:  # noqa: BLE001 - a build without the X-ray view mode: the overlay still shows hidden edges
                pass
        self._repaint()
        self.win.notice(f"X-ray {'on: hidden elements show and can be picked' if self.xray else 'off'}", 2500)

    # -- ops ---------------------------------------------------------------------------------------------------
    def _faces(self) -> list[Shown]:
        return [s for s in (self._resolve_shown(n) for n in self.selection) if s is not None and s.kind == "face"]

    def start(self, kind: str, menu: bool = False) -> None:
        """G R S E I Ctrl+B Ctrl+R: start a tool on the selection (Blender's modal tools). ``menu``: picked in a menu, so the mouse
        is still up there."""
        if self.modal is not None:
            return
        self._start(kind)
        if self.modal is not None and menu:
            self.modal.loose = 0.0

    def _start(self, kind: str) -> None:
        pos = self.view.mapFromGlobal(self.view.cursor().pos())
        pos = QPointF(pos)
        sel = list(self.selection)
        k = self._sel_kind()
        if kind == "loopcut":
            self.modal = Modal("loopcut", [], pos, pos, count=1)
            self.modal.hover_edge = self.feature_at(pos, "edge") or self._edge_near(pos)
            if k == "edge" and len(sel) == 1:  # keyboard path: the selected edge, until the mouse hovers another
                self.modal.hover_edge = sel[0]
            self._label()
            self._repaint()
            return
        if kind == "knife":
            self.start_knife()
            return
        if not sel:
            self.win.notice("Select something first (1 2 3 4 pick what you select)", 3000)
            return
        need = {"move": ("face", "part", "edge", "corner"), "rotate": ("part", "face", "edge", "corner"),
                "scale": ("part", "face", "edge", "corner"), "extrude": ("face",), "inset": ("face",),
                "bevel": ("edge",), "crease": ("edge",), "spin": ("face",), "cslide": ("edge",)}[kind]  # fmt: skip
        if kind == "bevel" and k == "face":  # as in Blender: the edges round the selected faces
            self.set_select_mode("edge")
            sel, k = list(self.selection), "edge"
        if k not in need or not sel:
            words = {"face": "faces (press 3)", "part": "parts (press 4)", "edge": "edges (press 2)", "corner": "vertices (press 1)"}
            self.win.notice(f"{kind.title()} works on {' or '.join(words[n] for n in need)}", 4000)
            return
        if why := self.needs_cage(kind):  # before the drag, not after it
            self.win.notice(why, 5000)
            return
        if kind == "spin" and len(sel) != 1:
            self.win.notice("Spin sweeps one face: select it alone", 4000)
            return
        piv = None
        if kind in ("move", "rotate", "scale", "spin"):  # the median of what is selected
            cs = [s.centre for s in (self._resolve_shown(n) for n in sel) if s is not None]
            piv = np.mean(cs, 0) if cs else None
        self.modal = Modal(kind, sel, pos, pos, pivot=piv,
                           value=[0.0, 0.0, 0.0] if (k in VECTOR_MOVES and kind == "move") else
                           (1.0 if kind == "scale" else (90.0 if kind == "spin" else 0.0)))  # fmt: skip
        if kind == "crease":
            s0 = self._resolve_shown(sel[0])
            self.modal.value = 1.0 if s0 is None else float(s0.info.get("weight", 0.0))
        if kind == "spin":
            self._spin_hinge(self.modal, pos)
        if kind == "bevel":
            self.modal.profile = self.win.field_tool_settings.get("bevel_mode", "round") \
                if hasattr(self.win, "field_tool_settings") else "round"
        self.view.setFocus()
        self._label()
        self._repaint()

    def start_knife(self) -> None:
        """K: click on a flat face to draw a cut along it (click the first point again to close a loop, Return cuts an
        edge-to-edge line), or on a poly cage click corners and edges to cut across faces; Esc gives up."""
        pos = QPointF(self.view.mapFromGlobal(self.view.cursor().pos()))
        self.modal = Modal("knife", [], pos, pos)
        self._stage_note(KNIFE_NOTE)
        self.view.setFocus()
        self._label()
        self._repaint()

    def knife_point(self, pos: QPointF) -> bool:
        """A knife click: on a field face, where the click meets that face's plane; on a cage, the corner under
        the cursor, else where on the edge under it."""
        m = self.modal
        if m is None:
            return False
        if m.face is not None or (not m.path and self._knife_face(m, pos)):
            return self._knife_on_face(m, pos)
        name = self.feature_at(pos, "corner")
        if name is not None:
            s = self._resolve_shown(name)
            if s is not None:
                m.path.append((name, None, s.centre))
                self._label()
                return True
        name = self.feature_at(pos, "edge")
        s = self._resolve_shown(name) if name else None
        if s is None or s.closed or len(s.info.get("edges", [None])) != 1:
            self.win.notice("Knife: click vertices or edges (one edge at a time) to draw the cut; Return cuts", 3000)
            return False
        if m.path and m.path[-1][0] == name:
            return False
        xy, _ = self._project(s.pts)
        best, at = 1e18, s.centre
        for i in range(len(xy) - 1):  # the nearest point on the drawn edge, back in the world
            a, b = xy[i], xy[i + 1]
            ab = b - a
            u = float(np.clip(((pos.x() - a[0]) * ab[0] + (pos.y() - a[1]) * ab[1]) / max(float(ab @ ab), 1e-9), 0, 1))
            d = math.hypot(a[0] + u * ab[0] - pos.x(), a[1] + u * ab[1] - pos.y())
            if d < best:
                best, at = d, s.pts[i] + u * (s.pts[i + 1] - s.pts[i])
        m.path.append((name, at, at))
        self._label()
        return True

    def _knife_face(self, m: Modal, pos: QPointF) -> bool:
        """Start a field knife when the first click lands on a face of a shape that isn't a poly cage."""
        name = self.feature_at(pos, "face")
        f = self.field()
        if name is None or f is None:
            return False
        from ..fields import features as F
        from ..fields.model import FieldError

        r = f.recipe()
        try:
            feat = F.resolve(r, name)
        except FieldError:
            return False
        n = r.nodes.get(feat.owner) or {}
        role = F.split(name)[1]
        box_face = n.get("kind") == "box" and not float(n.get("round", 0.0)) and role in F.BOX_FACES
        if not (box_face or (F.prism(n) and role in ("+z", "-z"))) or feat.refs[0].get("inside"):
            self.win.notice("Knife: click a flat box face or a knife cut's cap (on a poly cage: vertices and edges)",
                            3000)  # fmt: skip
            return False
        m.face, m.plane = name, (np.asarray(feat.point, float), np.asarray(feat.normal, float))
        return True

    def _knife_on_face(self, m: Modal, pos: QPointF) -> bool:
        if m.plane is None:
            return False
        p0, nrm = m.plane
        q = self._ray_on(pos, p0, nrm)
        if q is None:
            return False
        if self._on_first(m, pos):  # the loop closes and cuts
            m.path.append((m.face, None, m.path[0][2]))
            self.confirm()
            return True
        m.path.append((m.face, None, q))
        self._knife_aim(m, pos)
        self._label()
        return True

    def _ray_on(self, pos: QPointF, at, nrm) -> np.ndarray | None:
        """Where the cursor's ray meets the plane through ``at`` square to ``nrm``."""
        o, d = self.view._ray(pos)
        o, d = np.asarray(o, float), np.asarray(d, float)
        den = float(d @ nrm)
        return None if abs(den) < 1e-9 else o + float((at - o) @ nrm) / den * d

    def _on_first(self, m: Modal, pos: QPointF) -> bool:
        """The cursor is back on the field knife's first point, with enough points for a loop."""
        if m.face is None or len(m.path) < 3:
            return False
        xy, _ = self._project(np.asarray([m.path[0][2]]))
        return math.hypot(xy[0][0] - pos.x(), xy[0][1] - pos.y()) < 12

    def _knife_aim(self, m: Modal, pos: QPointF) -> None:
        """Where the next click lands, and what the knife cuts out as drawn: the closed loop with the cursor on the
        first point, else the open line's side (what Return cuts; after one click, the line to the cursor)."""
        m.at, m.closes, m.region, m.refusal = None, self._on_first(m, pos), None, ""
        if not m.path:
            return
        on_face = m.face is not None and m.plane is not None
        p0, nrm = m.plane if on_face else (m.path[-1][2], np.asarray(self.view.camera.basis()[0], float))
        m.at = m.path[0][2] if m.closes else self._ray_on(pos, p0, nrm)
        f = self.field()
        if not on_face or f is None or m.at is None:
            return
        from ..fields import edit as ED
        from ..fields.model import FieldError

        pts = [q for _, _, q in m.path]
        try:
            m.region = ED.knife_outline(f.recipe(), m.face, [*pts, m.at] if m.closes or len(pts) < 2 else pts)
        except FieldError as e:
            m.refusal = str(e)

    def _spin_hinge(self, m: Modal, pos: QPointF) -> None:
        """Spin turns about the selected face's side nearest the cursor (a hinge); X Y Z pick a world axis."""
        s = self._resolve_shown(m.targets[0])
        if s is None or not s.closed:
            return
        xy, _ = self._project(s.pts)
        n = len(xy)
        best, k = 1e18, 0
        for i in range(n):
            a, b = xy[i], xy[(i + 1) % n]
            mid = 0.5 * (a + b)
            d = math.hypot(mid[0] - pos.x(), mid[1] - pos.y())
            if d < best:
                best, k = d, i
        a, b = s.pts[k], s.pts[(k + 1) % n]
        d = b - a
        if np.linalg.norm(d) > 1e-12:  # the axis runs beside that side, half the way out again: an elbow
            m.spin_axis = d / np.linalg.norm(d)
            mid = 0.5 * (a + b)
            m.pivot = mid + 0.5 * (mid - s.centre)

    def toggle_proportional(self, cycle: bool = False) -> None:
        """O: proportional editing on or off; Shift+O: the falloff curve. Wheel or Page Up/Down sets the size."""
        if cycle:
            self.prop_curve = FALLOFF_CYCLE[(FALLOFF_CYCLE.index(self.prop_curve) + 1) % len(FALLOFF_CYCLE)]
            self.prop_on = True
        else:
            self.prop_on = not self.prop_on
        self.win.notice(f"Proportional editing {'on' if self.prop_on else 'off'} · {self.prop_curve} · "
                        f"{lengths.words(self.prop_radius)} (wheel while moving: size)", 3000)  # fmt: skip
        self.changed.emit()

    def _open_pie(self) -> None:
        """Round the mouse, or round the selection when the mouse is not over the view (the pie was asked for in a menu)."""
        pie, at = self.pie, QPointF(self.view.mapFromGlobal(self.view.cursor().pos()))
        assert pie is not None  # (just made)
        if self.view.clear_rect().contains(at.toPoint()):
            pie.popup(at)
            return
        r = self.selection_rect()
        mid = QPointF(self.view.clear_rect().center()) if r is None else r.center()
        pie.popup(mid)

    def needs_cage(self, kind: str) -> str:
        """Why this tool can't work on what is selected, when only a cage's own vertices, edges and faces can do it ("": it can)."""
        k = self._sel_kind()
        if not self.selection or not (kind in CAGE_TOOLS or kind in ("move", "rotate", "scale") and k in ("edge", "corner")
                                      or kind in ("rotate", "scale") and k == "face"):  # fmt: skip
            return ""
        from ..fields import features as F

        if kind == "rotate" and k == "face" and (en := self.edit_node()) is not None:  # an extrude's outer face turns the block it made
            ops = self.win.engine.field_edit_ops(en, frame=float(self.win.slider.value()))["ops"]
            ends = {f"{o['id']}.{F.split(str(o['target']))[1]}" for o in ops if o["op"] == "extrude" and isinstance(o["target"], str)}
            if set(self.selection) <= ends:
                return ""
        cages = self._cage_parts()
        return "" if all(set(F.owners_of(n)) <= cages for n in self.selection) else NEEDS_CAGE

    def merge_pie(self) -> None:
        """M: merge the selected corners (or a part's close corners, By Distance)."""
        if not self.selection:
            self.win.notice("Merge (M): select vertices (1), or a part (4) to merge by distance", 3000)
            return
        if why := self.needs_cage("merge"):
            self.win.notice(why, 5000)
            return
        self.pie = PieMenu(self.view, "Merge", MERGE_ITEMS)

        def chose(k):
            sel = list(self.selection)
            if k == "distance":
                owners = list(dict.fromkeys(self._owner(n) for n in sel))
                self._send_op("merge", owners, 1e-4)
            elif self._sel_kind() == "part":
                self.win.notice("Merge at a point takes vertices (1), edges (2) or faces (3)", 3000)
            else:
                self._send_op("merge", sel, None, at=k)
                self.selection = []

        self.pie.chosen.connect(chose)
        self._open_pie()

    def edge_pie(self) -> None:
        """Ctrl+E: Bridge Faces, Edge Slide, Crease, Dissolve."""
        self.pie = PieMenu(self.view, "Edge", EDGE_ITEMS)

        def chose(k):
            if k == "bridge":
                self.one_key("bridge")
            elif k == "slide":
                self.start("cslide")
            elif k == "crease":
                self.start("crease")
            else:
                self.one_key("dissolve")

        self.pie.chosen.connect(chose)
        self._open_pie()

    def extrude_pie(self) -> None:
        """Alt+E: Extrude Region, Spin, Convert to Cage."""
        self.pie = PieMenu(self.view, "Extrude", EXTRUDE_ITEMS)

        def chose(k):
            if k == "cage":
                self.to_cage()
            else:
                self.start(k)

        self.pie.chosen.connect(chose)
        self._open_pie()

    def to_cage(self) -> None:
        """Turn the selected parts (or the parts of what is selected) into poly cages, one undo step."""
        owners = list(dict.fromkeys(self._owner(n) for n in self.selection))
        if not owners:
            self.win.notice("Convert to Cage: select a part (press 4) or anything on it", 3000)
            return
        self._send_op("cage", owners, None)

    @staticmethod
    def _owner(name: str) -> str:
        from ..fields import features as F

        return F.owners_of(name)[0]

    def _loopcut_of(self, edge: str) -> int | None:
        """The loop cut op whose pieces meet at this edge (G G slides it)."""
        en = self.edit_node()
        if en is None:
            return None
        from ..fields import edit as ED
        from ..fields import features as F

        ops = ED.parse(self.win.engine.scene.graph["nodes"][en]["params"].get("ops", "[]"))
        owners = set(F.owners_of(edge))
        for i, o in enumerate(ops):
            if o["op"] == "loopcut":
                ids = {o["id"], *(f"{o['id']}-{k}" for k in range(1, int(o.get("count", 1)) + 1))}
                if owners & ids:
                    return i
        return None

    def start_slide(self, edge: str) -> None:
        i = self._loopcut_of(edge)
        if i is None:
            self.win.notice("G G slides a loop cut: select an edge where a loop cut's pieces meet", 4000)
            return
        from ..fields import edit as ED

        en = self.edit_node()
        op = ED.parse(self.win.engine.scene.graph["nodes"][en]["params"]["ops"])[i]
        pos = QPointF(self.view.mapFromGlobal(self.view.cursor().pos()))
        self.modal = Modal("slide", [edge], pos, pos, slide=float(op.get("slide", 0.0)), op_index=i,
                           value=float(op.get("slide", 0.0)))  # fmt: skip
        self._label()

    def _unit_px(self, at: np.ndarray) -> float:
        """Metres per screen pixel at a world point's depth."""
        v = self.view
        _, z = self._project(at[None])
        return float(max(z[0], 1e-6) * 2.0 * math.tan(0.5 * v.camera.fov) / v.view_height())

    def _screen_dir(self, at: np.ndarray, d: np.ndarray) -> np.ndarray:
        """Screen pixels per metre along world direction d at point at (a 2-vector)."""
        xy, _ = self._project(np.stack([at, at + 1e-3 * d]))
        return (xy[1] - xy[0]) / 1e-3

    def modal_move(self, pos: QPointF, mods) -> None:
        m = self.modal
        if m is None:
            return
        m.cursor = pos
        if m.loose is not None:  # still on the way from the menu to the shape
            now = time.monotonic()
            if m.loose == 0.0 or now - m.loose < FROM_MENU_REST:
                m.loose, m.start = now, pos
            else:
                m.loose = None
        if m.typed:
            self._label()
            return
        dx, dy = pos.x() - m.start.x(), pos.y() - m.start.y()
        fine = 0.1 if mods & Qt.KeyboardModifier.ShiftModifier else 1.0
        snap = self.snap_on != bool(mods & Qt.KeyboardModifier.ControlModifier)
        if m.kind == "loopcut":
            if m.stage == 0:
                m.hover_edge = self.feature_at(pos, "edge") or self._edge_near(pos)
            else:
                m.slide = self._slide_from(m, pos)
            self._label()
            return
        if m.kind in ("slide", "cslide"):
            m.value = m.slide = self._slide_from(m, pos)
            self._label()
            return
        if m.kind == "knife":
            self._knife_aim(m, pos)
            self._label()
            return
        if m.kind == "crease":
            s0 = self._resolve_shown(m.targets[0])
            w0 = 0.0 if s0 is None else float(s0.info.get("weight", 0.0))
            v = w0 + dx / 200.0 * fine
            m.value = float(np.clip(round(v * 10) / 10 if snap else v, 0.0, 1.0))
            self._label()
            return
        first = self._resolve_shown(m.targets[0])
        if first is None:
            return
        at = first.centre
        if m.kind in ("move", "extrude") and first.kind == "face" and first.normal is not None:
            nrm = np.asarray(first.normal, np.float64)
            sd = self._screen_dir(at, nrm)
            n2 = float(sd @ sd)
            amount = (dx * sd[0] + dy * sd[1]) / n2 if n2 > 1e-9 else 0.0
            amount *= fine
            target = self._snap_point(pos, m) if snap and self.snap_target != "increment" else None
            if target is not None:
                amount = float((target - at) @ nrm)
            elif snap:
                amount = round(amount * MM / (0.1 if fine < 1 else 1.0)) * (0.1 if fine < 1 else 1.0) / MM
            m.value = amount
        elif m.kind == "move":  # a part: in the view plane, or along the axis
            u = self._unit_px(at)
            _, r, up = self.view.camera.basis()
            vec = (dx * r - dy * up) * u * fine
            if m.axis is not None:
                e = np.eye(3)[m.axis]
                sd = self._screen_dir(at, e)
                n2 = float(sd @ sd)
                vec = e * ((dx * sd[0] + dy * sd[1]) / n2 if n2 > 1e-9 else 0.0) * fine
            target = self._snap_point(pos, m) if snap and self.snap_target != "increment" else None
            if target is not None:
                vec = target - (m.pivot if m.pivot is not None else at)
                if m.axis is not None:
                    vec = np.eye(3)[m.axis] * vec[m.axis]
            elif snap:
                vec = np.round(vec * MM) / MM
            m.value = [float(v) for v in vec]
        elif m.kind in ("rotate", "spin"):
            c = self._project((m.pivot if m.pivot is not None else at)[None])[0][0]
            a0 = math.atan2(m.start.y() - c[1], m.start.x() - c[0])
            a1 = math.atan2(pos.y() - c[1], pos.x() - c[0])
            deg = -math.degrees(a1 - a0) * fine
            if snap:
                deg = round(deg / 5.0) * 5.0
            m.value = deg
        elif m.kind == "scale":
            c = self._project((m.pivot if m.pivot is not None else at)[None])[0][0]
            d0 = max(1.0, math.hypot(m.start.x() - c[0], m.start.y() - c[1]))
            d1 = math.hypot(pos.x() - c[0], pos.y() - c[1])
            fac = 1.0 + (d1 / d0 - 1.0) * fine
            if snap:
                fac = round(fac * 10) / 10
            m.value = max(fac, 1e-3)
        elif m.kind == "inset":
            c = self._project(at[None])[0][0]
            d0 = math.hypot(m.start.x() - c[0], m.start.y() - c[1])
            d1 = math.hypot(pos.x() - c[0], pos.y() - c[1])
            t = max(0.0, (d1 - d0) if m.outset else (d0 - d1)) * self._unit_px(at) * fine
            if snap:
                t = round(t * MM) / MM
            m.value = t
        elif m.kind == "bevel":
            r = math.hypot(dx, dy) * self._unit_px(at) * 0.5 * fine
            if snap:
                r = round(r * MM * 2) / (MM * 2)
            m.value = max(r, 1e-5)
        self._label()

    def _slide_from(self, m: Modal, pos: QPointF) -> float:
        edge = m.targets[0] if m.targets else m.hover_edge
        s = self._resolve_shown(edge) if edge else None
        if s is None or s.kind != "edge" or s.closed:
            return 0.0
        xy, _ = self._project(s.pts)
        seg = xy[1] - xy[0]
        L2 = float(seg @ seg)
        if L2 < 1e-6:
            return 0.0
        t = ((pos.x() - m.start.x()) * seg[0] + (pos.y() - m.start.y()) * seg[1]) / L2
        return float(np.clip(t * (m.count + 1), -0.95, 0.95))

    def _snap_point(self, pos: QPointF, m: Modal) -> np.ndarray | None:
        kind = {"vertex": "corner", "edge": "edge", "face": "face"}[self.snap_target]
        name = self.feature_at(pos, kind)
        if name is None or name in m.targets:
            return None
        s = self._resolve_shown(name)
        return None if s is None else s.centre

    def typed_value(self, m: Modal) -> Any:
        """The typed number in the tool's unit: a length in metres ("5mm" and "5cm" too), degrees, or a factor for scale."""
        if m.kind not in NOT_LENGTHS:
            return lengths.parse(m.typed)
        try:
            v = float(m.typed.replace(",", "."))
        except ValueError:
            return None
        if m.kind in ("rotate", "scale", "spin"):
            return v
        if m.kind in ("slide", "cslide"):
            return max(-0.95, min(0.95, v))
        return max(0.0, min(1.0, v))  # crease

    def modal_key(self, e) -> bool:
        m = self.modal
        if m is None:
            return False
        k, t = e.key(), e.text()
        if k in (Qt.Key.Key_Escape,):
            self.cancel_modal()
            return True
        if k in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.confirm()
            return True
        if k == Qt.Key.Key_Backspace and m.kind == "knife" and not m.typed and m.path:
            m.path.pop()
            if not m.path:
                m.face = m.plane = None
            self._knife_aim(m, m.cursor)
            self._label()
            return True
        if m.typed and t.lower() in ("m", "c") and m.kind not in NOT_LENGTHS and lengths.begun(m.typed + t.lower()):
            m.typed += t.lower()  # the unit of the length typed: 5mm, 5cm
            self._label()
            return True
        if k in (Qt.Key.Key_X, Qt.Key.Key_Y, Qt.Key.Key_Z) and m.kind in ("move", "rotate", "scale", "spin"):
            ax = {Qt.Key.Key_X: 0, Qt.Key.Key_Y: 1, Qt.Key.Key_Z: 2}[k]
            m.axis = None if m.axis == ax else ax
            if m.kind == "spin" and m.axis is None:
                self._spin_hinge(m, m.cursor)
            self.modal_move(m.cursor, e.modifiers())
            return True
        if k in (Qt.Key.Key_PageUp, Qt.Key.Key_PageDown) and self._prop_applies(m):
            self.prop_radius = float(min(10.0, max(1e-3, self.prop_radius * (1.25 if k == Qt.Key.Key_PageUp else 0.8))))
            self._label()
            return True
        if k == Qt.Key.Key_G and m.kind == "move":  # G G: slide the loop cut under the selection (or the edge loop)
            if len(m.targets) == 1 and self._kind_of(m.targets[0]) == "edge":
                self.modal = None
                if self._loopcut_of(m.targets[0]) is not None:
                    self.start_slide(m.targets[0])
                else:
                    self.start("cslide")
                return True
        if k == Qt.Key.Key_O and m.kind == "inset":  # Blender's Outset
            m.outset = not m.outset
            self.modal_move(m.cursor, Qt.KeyboardModifier.NoModifier)
            self._label()
            return True
        if k == Qt.Key.Key_C and m.kind == "bevel":
            m.profile = PROFILE_CYCLE[(PROFILE_CYCLE.index(m.profile) + 1) % len(PROFILE_CYCLE)]
            self._label()
            return True
        if t and (t.isdigit() or t in "-.,"):
            if m.kind == "knife":  # takes no numbers: its points are the clicks
                return True
            if t == "-" and m.typed.startswith("-"):
                m.typed = m.typed[1:]
            elif t == "-":
                m.typed = "-" + m.typed
            else:
                m.typed += t
            self._label()
            return True
        if k == Qt.Key.Key_Backspace and m.typed:
            m.typed = m.typed[:-1]
            self._label()
            return True
        return True  # every other key is swallowed while a tool runs (as Blender does)

    def modal_wheel(self, e) -> bool:
        m = self.modal
        if m is None:
            return False
        step = 1 if e.angleDelta().y() > 0 else -1
        if m.kind == "bevel":
            if e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                m.shape = float(min(1.0, max(0.0, m.shape + 0.05 * step)))
                m.profile = "curve"
            else:
                m.segments = int(min(64, max(0, m.segments + step)))
            self._label()
            return True
        if m.kind == "loopcut":
            m.count = int(min(64, max(1, m.count + step)))
            self._label()
            return True
        if m.kind == "spin":
            m.steps = int(min(256, max(1, m.steps + step)))
            self._label()
            return True
        if self._prop_applies(m):
            self.prop_radius = float(min(10.0, max(1e-3, self.prop_radius * (1.1 if step > 0 else 1 / 1.1))))
            self._label()
            return True
        return False

    def _prop_applies(self, m: Modal) -> bool:
        return self.prop_on and m.kind in ("move", "rotate", "scale") and bool(m.targets) \
            and self._kind_of(m.targets[0]) != "part"

    def _final_value(self, m: Modal) -> Any:
        tv = self.typed_value(m) if m.typed else None
        if m.kind == "move" and self._kind_of(m.targets[0]) in VECTOR_MOVES:
            if tv is not None:
                vec = [0.0, 0.0, 0.0]
                vec[m.axis if m.axis is not None else 0] = tv
                return vec
            return m.value
        if m.kind == "rotate":
            deg = tv if tv is not None else m.value
            vec = [0.0, 0.0, 0.0]
            vec[m.axis if m.axis is not None else self._view_axis()] = float(deg)
            return vec
        if m.kind == "scale":
            f = tv if tv is not None else m.value
            if m.axis is None:
                return [float(f)] * 3
            vec = [1.0, 1.0, 1.0]
            vec[m.axis] = float(f)
            return vec
        return tv if tv is not None else m.value

    def _view_axis(self) -> int:
        f, _, _ = self.view.camera.basis()
        return int(np.argmax(np.abs(f)))

    def confirm(self) -> None:
        m = self.modal
        if m is None:
            return
        n = self.node()
        if n is None:
            self.cancel_modal()
            return
        if m.kind == "loopcut":
            if m.stage == 0:
                if m.hover_edge is None:
                    self.win.notice("Loop cut: hover a box edge (the cut runs across it); wheel sets how many", 4000)
                    return
                m.targets, m.stage, m.start = [m.hover_edge], 1, QPointF(m.cursor)
                self._label()
                return
            self.modal = None
            self._send_op("loopcut", m.targets, None, count=m.count, slide=round(m.slide, 4))
            return
        if m.kind == "knife":
            if len(m.path) < 2:
                self.win.notice("Knife: click at least two points, then Return", 3000)
                return
            self.modal = None
            if m.face is not None:
                pts = [[round(float(x), 9) for x in q] for _, _, q in m.path]
                self._send_op("knife", [m.face], None, path=pts)
                return
            path = [{"at": n} if p is None else {"at": n, "p": [round(float(x), 9) for x in p]}
                    for n, p, _ in m.path]  # fmt: skip
            self._send_op("knife", [m.path[0][0]], None, path=path)
            return
        self.modal = None
        if m.kind == "cslide":
            self._send_op("slide", m.targets, float(self._final_value(m)))
            return
        if m.kind == "crease":
            self._send_op("crease", m.targets, float(self._final_value(m)))
            self.win.notice("Edge Crease keeps an edge sharp where the cage is smoothed. On a cage that isn't, every edge is sharp already", 6000)
            return
        if m.kind == "spin":
            deg = float(self._final_value(m))
            if not 0.0 < abs(deg) < 360.0:
                self.win.notice("Spin turns by more than 0 and less than 360 degrees", 3000)
                self._clear_label()
                return
            ax = np.eye(3)[m.axis] if m.axis is not None else m.spin_axis
            opts = {"steps": int(m.steps)}
            if ax is not None:
                opts["axis"] = [round(float(x), 9) for x in ax]
            if m.pivot is not None:
                opts["pivot"] = [round(float(x), 9) for x in m.pivot]
            self._send_op("spin", m.targets, deg, **opts)
            return
        if m.kind == "slide":
            en = self.edit_node()
            v = self._final_value(m)
            self.win.send("field_edit_set", node=en, index=m.op_index, changes={"slide": float(v)},
                          frame=float(self.win.slider.value()))  # fmt: skip
            self._clear_label()
            return
        v = self._final_value(m)
        if m.kind in ("move", "extrude", "bevel") and isinstance(v, float) and abs(v) < 1e-7 and m.kind != "extrude":
            self._clear_label()
            return
        opts: dict = {}
        if m.kind == "bevel":
            opts = {"profile": m.profile, "segments": int(m.segments)}
            if m.profile in getattr(self.win, "BEVEL_MODES", ()):  # the next bevel starts with it (Blender keeps it)
                self.win.field_tool_settings["bevel_mode"] = m.profile
            if m.profile == "curve":
                opts["shape"] = round(m.shape, 3)
            v = float(max(v, 1e-5))
        if m.kind == "inset":
            opts = {"thickness": -float(v) if m.outset else float(v)}
            v = 0.0
        if m.kind in ("rotate", "scale") and m.pivot is not None and self.pivot != "individual" and len(m.targets) > 1:
            opts["pivot"] = [float(x) for x in m.pivot]
        if self._prop_applies(m):
            opts["falloff"] = {"radius": round(self.prop_radius, 6), "curve": self.prop_curve}
        self._send_op(m.kind, m.targets, v, **opts)

    def _send_op(self, kind: str, targets: list[str], value, **opts) -> None:
        n = self.node()
        args = {"node": n, "op": kind, "target": targets if len(targets) > 1 else targets[0],
                "frame": float(self.win.slider.value()), **opts}  # fmt: skip
        if value is not None:
            args["value"] = value
        if self.insert_at >= 0 and n and self.win.engine.edit_step(n, takes_more=True) and "at" not in opts:  # merge's at says where it merges
            args["at"] = self.insert_at  # moves on when the op lands (on_done), not if it is refused
        self._pending = (kind, list(targets))
        self.win.send_args("field_edit_op", args)
        self._clear_label()

    def cancel_modal(self) -> None:
        if self.modal is not None:
            self.modal = None
            self._clear_label()
            if self.overlay is not None:
                self._repaint()

    def _label(self) -> None:
        m = self.modal
        if m is None:
            return
        v: Any = self._final_value(m) if m.kind not in ("loopcut",) else None
        ax = "" if m.axis is None else f" along {'XYZ'[m.axis]}"
        typed = f"  [{m.typed}]" if m.typed else ""
        if m.kind == "loopcut":
            text = (f"Loop cut ×{m.count}  (wheel: more or fewer)" if m.stage == 0 else
                    f"Loop cut ×{m.count}: slide {m.slide:+.2f}  (click places, right-click keeps it centered)")
        elif m.kind in ("slide", "cslide"):
            text = f"Edge slide {float(v):+.2f}{typed}"
        elif m.kind == "knife":
            text = "Knife: click to close the loop and cut" if m.closes else f"Knife: {_n(len(m.path), 'point')}"
            if m.refusal and len(m.path) > 1:
                text += f"\nCan't cut yet: {m.refusal}"
        elif m.kind == "crease":
            text = f"Crease {float(v):.2f}  (0 smooth, 1 sharp){typed}"
        elif m.kind == "spin":
            about = f"world {'XYZ'[m.axis]}" if m.axis is not None else "the face's near side"
            text = f"Spin {float(v):+.1f}° × {m.steps} steps about {about}{typed}\nwheel: steps · X Y Z: axis"
        elif m.kind == "rotate":
            text = f"Rotate {max(v, key=abs):+.1f}°{ax}{typed}"
        elif m.kind == "scale":
            text = f"Scale ×{v[m.axis] if m.axis is not None else v[0]:.3f}{ax}{typed}"
        elif m.kind == "move" and isinstance(v, list):
            text = "Move " + "  ".join(f"{'XYZ'[i]} {lengths.words(v[i], sign=True)}" for i in range(3)) + f"{ax}{typed}"
        elif m.kind == "bevel":
            seg = f"  ·  Segments: {m.segments}" if m.segments else ""
            shape = f"  ·  Shape: {m.shape:.2f}" if m.profile == "curve" else ""
            text = (f"Bevel  Width: {lengths.words(float(v))}  ·  Profile: {m.profile.capitalize()}{shape}{seg}{typed}\n"
                    "Wheel: segments  ·  C: profile  ·  Shift+wheel: curve shape")
        elif m.kind == "inset":
            text = f"{'Outset' if m.outset else 'Inset'} {lengths.words(float(v))}{typed} · O: {'inwards' if m.outset else 'outwards'}"
        else:
            text = f"{m.kind.title()} {lengths.words(float(v), sign=True)}{typed}"
        if self.snap_on:
            text += f"  · snap {self.snap_target}"
        if self._prop_applies(m):
            text += f"  · proportional {self.prop_curve} {lengths.words(self.prop_radius)} (wheel)"
        self.label = (text, m.cursor)
        self.win.status_left.setText(text.split("\n")[0]) if hasattr(self.win, "status_left") else None
        if self.overlay is not None:
            self._repaint()

    label: tuple | None = None
    _bevelled: dict[str, list[np.ndarray]] = {}
    _bevel_ends = np.zeros((0, 3))

    def _stage_note(self, text: str) -> None:
        st = getattr(self.win, "stage", None)
        if st is not None and self._noted:
            st.set_note(text)

    def _clear_label(self) -> None:
        self.label = None
        self._stage_note(EDIT_NOTE)
        if self.overlay is not None:
            self._repaint()

    def on_done(self, name: str, result) -> None:
        """An Edit mode command came back: select what the op made (the extruded face, the inset face)."""
        if name in ("field_edit_op",) and isinstance(result, dict):
            pend = getattr(self, "_pending", None)
            self.active_op = result.get("index")
            if self.insert_at >= 0 and "ids" in result:
                self.insert_at += len(result["ids"])
            if result.get("promoted"):
                names = ", ".join(result["promoted"])
                self.win.notice(f"{names} {'is' if len(result['promoted']) == 1 else 'are'} now a poly cage "
                                "(Ctrl+Z keeps the primitive; Back to Parametric in the sidebar)", 6000)  # fmt: skip
            if result.get("selection"):
                self.selection = list(result["selection"])
            elif pend and pend[0] in ("extrude", "inset") and result.get("ids"):
                from ..fields import features as F

                roles = [F.split(t)[1] for t in pend[1]]
                self.selection = [f"{i}.{r}" for i, r in zip(result["ids"], roles, strict=False)]
            elif pend and pend[0] in ("delete", "dissolve", "bridge"):  # what was selected is gone
                self.selection = []
            said = DONE_WORDS.get(pend[0]) if pend and not result.get("promoted") else None
            if pend and said:
                what, kind = [self.shown(t) for t in pend[1]], self._kind_of(pend[1][0])
                self.win.notice(said.format(what=what[0] if len(what) == 1 else _n(len(what), kind)), 5000)
            self._pending = None
        if name == "field_edit_repair" and isinstance(result, dict) and "ops" in result:
            n = len(result["ops"])  # positions moved: keep what the box points at inside the list
            if self.active_op is not None and self.active_op >= n:
                self.active_op = None
            if self.insert_at >= n:
                self.insert_at = -1
        if self.mode == "edit":
            if self.field() is None:  # the field went away (undo, another scene): back to Object mode
                self.set_mode("object")
                return
            if name in ("load_scene", "new_scene"):
                self.selection, self.hidden, self.active_op, self.insert_at = [], set(), None, -1
            self.refresh()

    def on_failed(self, message: str) -> None:
        self._pending = None

    # -- snapping and pivot pies --------------------------------------------------------------------------
    def snap_pie(self) -> None:
        items = [("toggle", "Snap off" if self.snap_on else "Snap on")] + \
            [(t, t.title()) for t in SNAP_TARGETS]
        self.pie = PieMenu(self.view, "Snap", items, self.snap_target)

        def chose(k):
            if k == "toggle":
                self.snap_on = not self.snap_on
            else:
                self.snap_target, self.snap_on = k, True
            self.win.notice(f"Snap {'on' if self.snap_on else 'off'} · to {self.snap_target} (Ctrl flips it while "
                            "a tool runs)", 3000)  # fmt: skip

        self.pie.chosen.connect(chose)
        self._open_pie()

    def pivot_pie(self) -> None:
        self.pie = PieMenu(self.view, "Pivot", [(p, {"median": "Median Point", "individual": "Individual Origins",
                                                     "cursor": "Each part's center"}[p]) for p in PIVOTS], self.pivot)
        self.pie.chosen.connect(lambda k: (setattr(self, "pivot", k), self.win.notice(f"Pivot: {k}", 2500)))
        self._open_pie()

    # -- one-key ops ----------------------------------------------------------------------------------------
    def one_key(self, kind: str) -> None:
        k = self._sel_kind()
        sel = list(self.selection)
        if not sel:
            self.win.notice("Select something first", 2500)
            return
        if kind != "bridge" and (why := self.needs_cage(kind)) and not (kind == "dissolve" and k == "part"):
            self.win.notice(why, 5000)
            return
        if kind == "rip":
            if k != "edge":
                self.win.notice("Rip (V) opens a blended seam: select the edge where two parts meet (press 2)", 4000)
                return
            self._send_op("rip", sel, None)
        elif kind == "fill":
            if k not in ("face", "part"):
                self.win.notice("Fill Hole (F) closes a hole: select the hole's wall (3) or the cutter (4)", 4000)
                return
            self._send_op("fill", sel, None)
        elif kind == "delete" and k != "part":  # a cage stays closed: X on its elements dissolves them
            self.one_key("dissolve")
        elif kind == "delete":
            self._send_op("delete", sel, None)
        elif kind == "dissolve":
            if k == "part":
                self.win.notice("Dissolve (Ctrl+X) takes vertices (1), edges (2) or faces (3); X deletes parts", 4000)
                return
            self._send_op("dissolve", sel, None)
        elif kind == "bridge":
            if k != "face" or len(sel) != 2:
                self.win.notice("Bridge joins two faces of a cage: select both (3), e.g. two insets facing", 4000)
                return
            if why := self.needs_cage("bridge"):
                self.win.notice(why, 5000)
                return
            self._send_op("bridge", sel, None)

    # -- the panel and status ----------------------------------------------------------------------------------
    def summary(self) -> str:
        if not self.selection:
            return f"Edit · {self.select_mode}"
        from ..fields import features as F

        k = {"corner": "vertex"}.get(kind := self._kind_of(self.selection[0]), kind)
        owners = sorted({F.owners_of(s)[0] for s in self.selection})
        of = self.shown(owners[0]) if len(owners) == 1 else f"{len(owners)} parts"
        n = len(self.selection)
        if k == "edge" and all(len(getattr(self, "_bevelled", {}).get(s, ())) == 2 for s in self.selection):
            k = "beveled edge"  # drawn as the two lines it has now
        cage = self._cage_parts()
        if len(owners) == 1 and owners[0] in cage:
            of += " (cage)"
        prop = f" · proportional {lengths.words(self.prop_radius)}" if self.prop_on else ""
        return (f"Edit · {_n(n, k)} of {of}" if k != "part" else
                f"Edit · {_n(n, 'part')}") + prop  # fmt: skip

    def shown(self, feature: str) -> str:
        """A shape or a feature of one, by the name the user sees in the list instead of its node's."""
        graph = self.win.engine.scene.graph
        return re.sub(r"[A-Za-z_]\w*", lambda m: SO.shown_name(graph, m[0]).split(" · ")[0] if m[0] in graph["nodes"] else m[0], feature)

    def said(self, feature: str) -> str:
        """A feature in words: the part's name, or which of its faces, edges or corners."""
        from ..fields import features as F

        kind = F.kind_of(feature)
        if kind == "part":
            return self.shown(feature)
        roles = [F.split(f)[1] for f in feature.split("|")]
        if all(re.fullmatch(r"[+-][xyz]", r) for r in roles):
            return f"{'/'.join(r.upper() for r in roles)} {kind}"
        return kind

    def _cage_parts(self) -> set[str]:
        f = self.field()
        if f is None:
            return set()
        try:
            return {k for k, n in f.recipe().nodes.items() if n.get("kind") == "cage"}
        except Exception:  # noqa: BLE001 - a field that can't build has no cages to show
            return set()

    def selection_rect(self):
        """The selection's screen rect (the cage tools aim at it), or None."""
        from PySide6.QtCore import QRectF

        pts = []
        for name in self.selection[:64]:
            s = self._resolve_shown(name)
            if s is not None:
                xy, z = self._project(s.pts)
                pts += [p for p, d in zip(xy, z, strict=False) if d > 1e-3]
        if not pts:
            return None
        a = np.asarray(pts, float)
        lo, hi = a.min(0), a.max(0)
        return QRectF(float(lo[0]), float(lo[1]), max(4.0, float(hi[0] - lo[0])), max(4.0, float(hi[1] - lo[1])))

    def model_rect(self):
        """The edited model's screen rect (its bounds' corners), or None."""
        f = self.field()
        if f is None:
            return None
        from PySide6.QtCore import QRectF

        lo, hi = (np.asarray(v, float) for v in f.bounds())
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        xy, z = self._project(corners)
        if (z <= 1e-3).any():
            return None
        a, b = xy.min(0), xy.max(0)
        return QRectF(float(a[0]), float(a[1]), float(b[0] - a[0]), float(b[1] - a[1]))

    def _op_for_selection(self) -> int | None:
        en = self.edit_node()
        if en is None or not self.selection:
            return None
        from ..fields import edit as ED

        ops = ED.parse(self.win.engine.scene.graph["nodes"][en]["params"].get("ops", "[]"))
        for i in range(len(ops) - 1, -1, -1):
            o = ops[i]
            if set(ED.targets_of(o)) & set(self.selection) or any(s.startswith(k + ".") for s in self.selection for k in (o["id"], *ED._made_ids(o))):
                return i
        return None

    def _sync_ui(self) -> None:
        w = self.win
        st = getattr(w, "stage", None)
        if st is not None:
            sculpt = getattr(w, "sculpt_mode", None)
            rig = getattr(w, "rig_mode", None)
            words = (self.summary() if self.mode == "edit" else
                     f"Sculpt · {sculpt.summary()}" if self.mode == "sculpt" and sculpt is not None else
                     f"Rig · {rig.summary()}" if self.mode == "rig" and rig is not None else
                     f"{MODE_WORDS[self.mode]} · {getattr(w, f'{self.mode}_mode').summary()}"
                     if self.mode in DRAW_MODES and getattr(w, f"{self.mode}_mode", None) is not None else None)
            st.set_mode(self.mode, words)
            st.set_select_mode(self.select_mode)
            if self.mode == "edit":  # the standing line says the mode's keys; Object mode gives the verb's back
                if not self._noted:
                    self._note_before = st._note
                    self._noted = True
                st.set_note(EDIT_NOTE)
            elif self._noted:
                st.set_note(self._note_before)
                self._noted = False
        sel = getattr(w, "sel_layer", None)
        if sel is not None:  # the object panel and marks step aside while Edit mode has its own
            on = self.mode not in ("edit", "sculpt", "rig", "paint", "parts")
            if sel.enabled != on:
                sel.enabled = on
                sel.sync() if on else sel.hide()
        box = getattr(w, "edit_panel", None)
        if box is not None:
            box.sync()

    # -- drawing ----------------------------------------------------------------------------------------------
    def paint(self, p: QPainter, w: int, h: int) -> None:
        if self.mode != "edit":
            return
        feats = self._features()
        sel = set(self.selection)
        kind = self._sel_kind()
        keyline = _col("edit.keyline")
        orange = _col("edit.select")
        wire = _col("edit.wire")
        wire_h = _col("edit.wire.hidden")
        behind = self.behind()
        # the mode frame: a thin rule round the view and the mode's word (never the colour alone)
        p.setPen(QPen(_col("edit.select", 0.55), 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        self.view.mode_frame(p)
        if self.overlays["features"]:
            for s in feats:
                if s.kind != "edge" or s.owner in self.hidden or s.name in self.hidden or s.name in behind:
                    continue
                if s.name in self._bevelled:  # the edge is gone: the two the bevel left in its place
                    pen = QPen(wire if s.visible else wire_h, 1.2 if s.visible else 1.0, Qt.PenStyle.SolidLine if s.visible else Qt.PenStyle.DashLine)
                    for pts in self._bevelled[s.name]:
                        self._line(p, pts, pen)
                    continue
                self._poly(p, s, QPen(wire if s.visible else wire_h, 1.2 if s.visible else 1.0,
                                      Qt.PenStyle.SolidLine if s.visible else Qt.PenStyle.DashLine))  # fmt: skip
        if self.overlays["handles"]:
            for s in feats:
                if s.kind == "corner" and (s.visible or self.xray) and s.owner not in self.hidden and s.name not in behind:
                    if len(self._bevel_ends) and np.linalg.norm(self._bevel_ends - s.pts[0], axis=1).min() < 1e-6:  # a bevel took it away
                        continue
                    xy, z = self._project(s.pts)
                    if z[0] > 0.01:
                        r = QRectF(xy[0, 0] - 2.5, xy[0, 1] - 2.5, 5, 5)
                        p.fillRect(r.adjusted(-1, -1, 1, 1), keyline)
                        p.fillRect(r, wire)
        if self.overlays["normals"]:
            for s in feats:
                if s.kind == "face" and s.normal is not None and (s.visible or self.xray):
                    L = 24 * self._unit_px(s.centre)
                    xy, z = self._project(np.stack([s.centre, s.centre + L * s.normal]))
                    if (z > 0.01).all():
                        p.setPen(QPen(_col("edit.normal"), 1.5))
                        p.drawLine(QPointF(*xy[0]), QPointF(*xy[1]))
        if self.overlays["creases"]:
            self._paint_creases(p)
        # hover: an outline (state 2); selected: filled over a dark keyline (state 3)
        if self.hover and self.hover not in sel and self.modal is None:
            s = self._resolve_shown(self.hover)
            if s is not None:
                self._mark(p, s, hover=True)
        for name in self.selection:
            s = self._resolve_shown(name)
            if s is not None:
                self._mark(p, s, hover=False)
        if self.modal is not None:
            self._paint_preview(p)
        if self._drag is not None:
            kind_, _press, pts = self._drag
            pen = QPen(_col("text"), 1, Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.setBrush(_col("text", 0.07))
            if kind_ == "paint":
                c = pts[-1]
                p.drawEllipse(c, self._paint_r, self._paint_r)
            else:
                p.drawPolygon(QPolygonF(pts))
        if self.drag_tool == "paint" and self._drag is None and self.modal is None:
            c = QPointF(self.view.mapFromGlobal(self.view.cursor().pos()))
            p.setPen(QPen(_col("text"), 1, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(c, self._paint_r, self._paint_r)
        if self.overlays["counts"]:
            self._paint_counts(p, feats)
        if self.label:
            self._paint_label(p, *self.label)
        del kind, orange

    def _line(self, p: QPainter, pts: np.ndarray, pen: QPen) -> None:
        xy, z = self._project(pts)
        if (z > 0.01).all():
            p.setPen(pen)
            p.drawPolyline(QPolygonF([QPointF(float(a), float(b)) for a, b in xy]))

    def _poly(self, p: QPainter, s: Shown, pen: QPen) -> None:
        xy, z = self._project(s.pts)
        if (z <= 0.01).any():
            return
        p.setPen(pen)
        pts = [QPointF(float(a), float(b)) for a, b in xy]
        if s.closed:
            p.drawPolygon(QPolygonF(pts))
        else:
            p.drawPolyline(QPolygonF(pts))

    def _mark(self, p: QPainter, s: Shown, hover: bool) -> None:
        keyline, orange = _col("edit.keyline"), _col("edit.select")
        if s.kind == "edge" and (lines := getattr(self, "_bevelled", {}).get(s.name)):  # marked where its bevel is, not where it was
            for ln in lines:
                self._mark(p, replace(s, name="", pts=np.asarray(ln)), hover)
            return
        xy, z = self._project(s.pts)
        if (z <= 0.01).any():
            return
        pts = [QPointF(float(a), float(b)) for a, b in xy]
        p.setBrush(Qt.BrushStyle.NoBrush)
        if s.kind == "corner":
            c = pts[0]
            r = 5.0 if not hover else 6.0
            if hover:
                p.setPen(QPen(keyline, 4))
                p.drawEllipse(c, r, r)
                p.setPen(QPen(orange, 2))
                p.drawEllipse(c, r, r)
            else:
                p.fillRect(QRectF(c.x() - r - 1.5, c.y() - r - 1.5, 2 * r + 3, 2 * r + 3), keyline)
                p.fillRect(QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r), orange)
            return
        if s.kind == "edge":
            # two thin rails either side of the edge, never on it: the real edge stays in view to judge how crisp
            # it is (a thick line over it hid exactly that)
            style = Qt.PenStyle.SolidLine if not hover else Qt.PenStyle.DashLine
            for side in (-1.0, 1.0):
                rail = QPolygonF(_offset_line(xy, side * EDGE_RAIL_GAP, s.closed))
                for pen_ in (QPen(keyline, 2.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap),
                             QPen(orange, 1.25, style, Qt.PenCapStyle.FlatCap)):
                    p.setPen(pen_)
                    (p.drawPolygon if s.closed else p.drawPolyline)(rail)
            if not hover and not s.closed:  # selected edges get end ticks: a shape cue, not only a colour
                for a, b in ((xy[0], xy[1]), (xy[-1], xy[-2])):
                    d = np.asarray(a, float) - np.asarray(b, float)
                    d = d / max(float(np.hypot(*d)), 1e-9)
                    nrm = np.array([-d[1], d[0]]) * (EDGE_RAIL_GAP + 3.0)
                    p.setPen(QPen(orange, 1.25))
                    p.drawLine(QPointF(*(a + nrm)), QPointF(*(a - nrm)))
            return
        if s.kind == "face":
            if s.closed:
                poly = QPainterPath()
                poly.addPolygon(QPolygonF(pts))
                poly.closeSubpath()
                for h in s.holes:
                    cut = QPainterPath()
                    cut.addPolygon(QPolygonF([QPointF(float(a), float(b)) for a, b in self._project(h)[0]]))
                    cut.closeSubpath()
                    poly = poly.subtracted(cut)
                if not hover:
                    p.setBrush(QBrush(_col("edit.select.fill")))
                p.setPen(QPen(keyline, 2.5))
                p.drawPath(poly)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(orange, 1.25, Qt.PenStyle.SolidLine if not hover else Qt.PenStyle.DashLine))
                p.drawPath(poly)
                if not hover:  # a dot in the middle (Blender's face dot)
                    c = self._project(s.centre[None])[0][0]
                    p.fillRect(QRectF(c[0] - 3.5, c[1] - 3.5, 7, 7), keyline)
                    p.fillRect(QRectF(c[0] - 2.5, c[1] - 2.5, 5, 5), orange)
            else:
                c = pts[0]
                p.setPen(QPen(keyline, 5))
                p.drawEllipse(c, 9, 9)
                p.setPen(QPen(orange, 2.5 if not hover else 1.5))
                p.drawEllipse(c, 9, 9)
            return
        # part: its box, corner brackets in orange
        lo, hi = xy.min(0), xy.max(0)
        r = QRectF(lo[0] - 4, lo[1] - 4, hi[0] - lo[0] + 8, hi[1] - lo[1] + 8)
        L = min(16.0, r.width() / 3, r.height() / 3)
        for pen in (QPen(keyline, 6), QPen(orange, 2.5 if not hover else 1.5)):
            p.setPen(pen)
            for (x, y, sx, sy) in ((r.left(), r.top(), 1, 1), (r.right(), r.top(), -1, 1),
                                   (r.left(), r.bottom(), 1, -1), (r.right(), r.bottom(), -1, -1)):
                p.drawLine(QPointF(x, y), QPointF(x + sx * L, y))
                p.drawLine(QPointF(x, y), QPointF(x, y + sy * L))
        if not hover:
            p.setPen(QPen(orange, 1, Qt.PenStyle.DotLine))
            p.drawRect(r)

    def _paint_creases(self, p: QPainter) -> None:
        """Bevelled edges (Edit Shape bevels) drawn dashed in the crease colour with their radius: the sharp /
        crease overlay (sharp edges are the plain feature lines)."""
        en = self.edit_node()
        if en is None:
            return
        from ..fields import edit as ED

        try:
            ops = ED.parse(self.win.engine.scene.graph["nodes"][en]["params"].get("ops", "[]"))
        except Exception:  # noqa: BLE001
            return
        rep = self.edit_report()
        for i, o in enumerate(ops):
            if o["op"] != "bevel" or (i < len(rep) and rep[i]["status"] not in ("ok", "moved")):
                continue
            row = rep[i] if i < len(rep) else {}
            for name in (row.get("resolved", o["target"]), *(row.get("with") or o.get("with") or ())):
                if name not in self._bevelled and (s := self._resolve_shown(name)) is not None:
                    self._poly(p, s, QPen(_col("edit.crease"), 1.5, Qt.PenStyle.DashLine))

    def _paint_preview(self, p: QPainter) -> None:
        m = self.modal
        if m is None:
            return
        pen = QPen(_col("text"), 1.5, Qt.PenStyle.DashLine)
        polys: list[tuple[np.ndarray, bool]] = []
        v: Any = self._final_value(m) if m.kind != "loopcut" else None
        if m.kind == "loopcut":
            edge = m.targets[0] if m.targets else m.hover_edge
            s = self._resolve_shown(edge) if edge else None
            if s is not None and not s.closed:
                polys += self._cut_rings(s, m.count, m.slide)
                self._mark(p, s, hover=True)
        elif m.kind in ("slide", "cslide", "crease"):
            s = self._resolve_shown(m.targets[0])
            if s is not None:
                self._mark(p, s, hover=True)
        elif m.kind == "knife":
            self._paint_knife(p, m)
        else:
            for name in m.targets:
                s = self._resolve_shown(name)
                if s is None:
                    continue
                if s.kind == "face" and s.closed:
                    if m.kind in ("move", "extrude") and s.normal is not None:
                        off = float(v) * np.asarray(s.normal, np.float64)
                        polys.append((s.pts + off, True))
                        if m.kind == "extrude":
                            for q in s.pts:
                                polys.append((np.stack([q, q + off]), False))
                    elif m.kind == "inset" and len(s.pts) == 4:
                        c = s.centre
                        u, w = s.info.get("u"), s.info.get("v")
                        if u is not None and w is not None:
                            t = -float(v) if m.outset else float(v)
                            uu = u * max(0.0, 1 - t / max(np.linalg.norm(u), 1e-9))
                            ww = w * max(0.0, 1 - t / max(np.linalg.norm(w), 1e-9))
                            polys.append((np.array([c + uu + ww, c - uu + ww, c - uu - ww, c + uu - ww]), True))
                elif s.kind == "edge" and m.kind == "bevel" and not s.closed:
                    n0, n1, d = s.info["n0"], s.info["n1"], s.info["d"]
                    for nn, other in ((n0, n1), (n1, n0)):
                        t = np.cross(d, nn)
                        t = t if t @ other < 0 else -t
                        t /= np.linalg.norm(t)
                        polys.append((s.pts + float(v) * t, False))
                elif s.kind in ("edge", "corner") and m.kind == "move" and isinstance(v, list):
                    moved = s.pts + np.asarray(v, float)
                    polys.append((moved, s.closed) if len(moved) > 1 else (np.stack([s.pts[0], moved[0]]), False))
                elif s.kind == "part":
                    piv = m.pivot if m.pivot is not None else s.centre
                    pts = s.pts
                    if m.kind == "move":
                        pts = pts + np.asarray(v, float)
                    elif m.kind == "scale":
                        pts = piv + (pts - piv) * np.asarray(v, float)
                    elif m.kind == "rotate":
                        from ..fields.core import sdf

                        R = sdf.rotation_matrix(v)
                        pts = piv + (pts - piv) @ R.T
                    for a, b in ((0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6),
                                 (5, 7), (6, 7)):
                        polys.append((np.stack([pts[a], pts[b]]), False))
        for pts, closed in polys:
            self._poly(p, Shown("", "", "", pts, closed, pts[0], None, True), QPen(_col("edit.keyline"), 4))
            self._poly(p, Shown("", "", "", pts, closed, pts[0], None, True), pen)

    def _paint_knife(self, p: QPainter, m: Modal) -> None:
        """What the knife cuts out as drawn (filled, dashed round it), the line so far, its points and the piece to
        the cursor. In world points, so every open view shows it in its place."""
        if not m.path:
            return
        keyline, orange = _col("edit.keyline"), _col("edit.select")

        def screen(pts):
            xy, z = self._project(np.asarray(pts, float))
            return [QPointF(float(a), float(b)) for a, b in xy] if (z > 0.01).all() else []

        if m.region is not None and (edge := screen(m.region)):
            p.setPen(QPen(keyline, 3))
            p.setBrush(QBrush(_col("edit.select.fill")))
            p.drawPolygon(QPolygonF(edge))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(orange, 1.25, Qt.PenStyle.DashLine))
            p.drawPolygon(QPolygonF(edge))
        line = screen([q for _, _, q in m.path])
        if not line:
            return
        aim = screen([m.at]) if m.at is not None else []
        for pen_ in (QPen(keyline, 4), QPen(orange, 2)):
            p.setPen(pen_)
            p.drawPolyline(QPolygonF(line))
        for pen_ in (QPen(keyline, 3), QPen(orange, 1.25)):  # not placed yet: thinner
            p.setPen(pen_)
            p.drawPolyline(QPolygonF([line[-1], *aim]))
        for q in line:
            p.fillRect(QRectF(q.x() - 4.5, q.y() - 4.5, 9, 9), keyline)
            p.fillRect(QRectF(q.x() - 3, q.y() - 3, 6, 6), orange)
        if m.face is not None and len(line) >= 3:  # the point that closes the loop
            r = 9 if m.closes else 7
            for pen_ in (QPen(keyline, 4), QPen(orange, 2 if m.closes else 1.25)):
                p.setPen(pen_)
                p.drawEllipse(line[0], r, r)

    def _cut_rings(self, s: Shown, count: int, slide: float) -> list[tuple[np.ndarray, bool]]:
        """Where a loop cut across this box edge would run: one ring of four edges per cut."""
        f = self.field()
        if f is None:
            return []
        from ..fields import features as F

        shape = s.owner
        r = f.recipe()
        n = r.nodes.get(shape)
        if n is None or n["kind"] != "box":
            return []
        R, t, sc = F.frame(n)
        _, off = F.placement(r, shape)
        ax = int(np.argmax(np.abs(R.T @ s.info["d"])))
        h = 0.5 * np.asarray(n["size"], float) * sc
        o = [i for i in range(3) if i != ax]
        gap = 1.0 / (count + 1)
        out = []
        for k in range(count):
            f_ = (k + 1) * gap + slide * 0.5 * gap
            a = -h[ax] + 2 * h[ax] * f_
            loc = [np.zeros(3) for _ in range(4)]
            for j, (s0, s1) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
                loc[j][ax], loc[j][o[0]], loc[j][o[1]] = a, s0 * h[o[0]], s1 * h[o[1]]
            out.append((np.array([off + t + R @ q for q in loc]), True))
        return out

    def _how_many(self, feats: list[Shown]) -> dict[str, int]:
        """Vertices, edges, faces and parts as they are after the bevels: a bevel is one face with an edge on each side and at each end."""
        c = {k: sum(1 for s in feats if s.visible and s.kind == k) for k in ("corner", "edge", "face", "part")}
        if not len(self._bevel_ends):
            return c
        ends, at = np.unique(np.round(self._bevel_ends, 6), axis=0, return_counts=True)
        cut = len(self._bevel_ends) // 2
        gone = sum(1 for s in feats if s.visible and s.kind == "corner" and np.linalg.norm(ends - s.pts[0], axis=1).min() < 1e-5)
        c["corner"] += int(np.where(at >= 3, 3, 2).sum()) - gone
        c["edge"] += cut + int(np.where(at >= 3, 3, 1).sum())
        c["face"] += cut + int((at >= 3).sum())
        return c

    def _paint_counts(self, p: QPainter, feats: list[Shown]) -> None:
        c = self._how_many(feats)
        en = self.edit_node()
        extra = ""
        if en is not None:
            rep = self.edit_report()
            red = sum(1 for r_ in rep if r_["status"] in ("red", "blocked"))
            extra = f"   ·   {_n(len(rep), 'edit')}" + (f", {red} need{'s' if red == 1 else ''} repair" if red else "")
        text = (f"Edit Mode · {self.select_mode.capitalize()}   {_n(c['corner'], 'vertex')} · {_n(c['edge'], 'edge')} · {_n(c['face'], 'face')} · "
                f"{_n(c['part'], 'part')}   ·   {len(self.selection)} selected{extra}"
                + ("   ·   X-RAY" if self.xray else ""))  # fmt: skip
        st = getattr(self.win, "stage", None)
        x = (st.left_x() if st is not None else 12)
        y = 12 if st is None else st.view_text.geometry().bottom() + 6 if st.view_text.isVisible() else st.top_y()  # under the view's own text
        f = QFont(self.view.font())
        f.setPixelSize(max(12, int(TOKENS.get("size.xs", 12))))
        p.setFont(f)
        fm = p.fontMetrics()
        r = QRectF(x, y, fm.horizontalAdvance(text) + 16, fm.height() + 8)
        p.fillRect(r, _col("bg.panel"))
        p.setPen(_col("text"))
        p.drawText(r, Qt.AlignmentFlag.AlignCenter, text)

    def _paint_label(self, p: QPainter, text: str, at: QPointF) -> None:
        f = QFont(self.view.font())
        f.setFamilies([n.strip().strip("'\"") for n in str(TOKENS.get("font.mono", "monospace")).split(",")])
        f.setPixelSize(max(12, int(TOKENS.get("size.xs", 12))))
        p.setFont(f)
        fm = p.fontMetrics()
        lines = text.split("\n")
        tw = max(fm.horizontalAdvance(t) for t in lines) + 14
        th = fm.height() * len(lines) + 8
        r = self.view.clear_rect()
        x = max(r.left() + 4.0, min(at.x() + 20, r.right() - tw - 4))
        y = max(r.top() + 4.0, min(at.y() + 16, r.bottom() - th - 4))
        p.fillRect(QRectF(x, y, tw, th), _col("bg.panel"))
        p.setPen(QPen(_col("border.strong"), 1))
        p.drawRect(QRectF(x, y, tw, th))
        for i, t in enumerate(lines):
            p.setPen(_col("text") if i == 0 else _col("text.dim"))
            p.drawText(QRectF(x + 7, y + 4 + i * fm.height(), tw, fm.height()), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, t)

    # -- events -----------------------------------------------------------------------------------------------
    def eventFilter(self, obj, e) -> bool:
        if obj is not self.view:
            return False
        if self.mode != "edit":  # Object mode: only Tab (Edit mode) and Ctrl+Tab (the mode pie) are ours
            if e.type() in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress) and e.key() == Qt.Key.Key_Tab \
                    and not e.modifiers() & (Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.AltModifier):
                e.accept()
                if e.type() == QEvent.Type.KeyPress:
                    self.show_pie() if e.modifiers() & Qt.KeyboardModifier.ControlModifier else self.set_mode("edit")
                return True
            return False
        t = e.type()
        if t == QEvent.Type.TabletPress:
            from PySide6.QtGui import QPointingDevice

            self.eraser = e.pointerType() == QPointingDevice.PointerType.Eraser
            return False
        if t == QEvent.Type.ShortcutOverride:
            if self._handles_key(e):
                e.accept()
                return True
            return False
        if t == QEvent.Type.KeyPress:
            return self._key_press(e)
        if t == QEvent.Type.Wheel and self.modal is not None:
            return self.modal_wheel(e)
        if t == QEvent.Type.Wheel and self.drag_tool == "paint" and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self._paint_r = float(min(200, max(4, self._paint_r * (1.1 if e.angleDelta().y() > 0 else 0.9))))
            self._repaint()
            return True
        if t == QEvent.Type.MouseButtonPress:
            return self._mouse_press(e)
        if t == QEvent.Type.MouseMove:
            return self._mouse_move(e)
        if t == QEvent.Type.MouseButtonRelease:
            return self._mouse_release(e)
        if t == QEvent.Type.Resize and self.overlay is not None:
            self.overlay.setGeometry(self.view.rect())
        return False

    KEYS = {Qt.Key.Key_G, Qt.Key.Key_R, Qt.Key.Key_S, Qt.Key.Key_E, Qt.Key.Key_I, Qt.Key.Key_B, Qt.Key.Key_A, Qt.Key.Key_H, Qt.Key.Key_L, Qt.Key.Key_V,
            Qt.Key.Key_F, Qt.Key.Key_X, Qt.Key.Key_Delete, Qt.Key.Key_W, Qt.Key.Key_C, Qt.Key.Key_Period, Qt.Key.Key_Z, Qt.Key.Key_Plus,
            Qt.Key.Key_Minus, Qt.Key.Key_Equal, Qt.Key.Key_Tab, Qt.Key.Key_K, Qt.Key.Key_M, Qt.Key.Key_O, *SELECT_KEYS}  # fmt: skip

    def _handles_key(self, e) -> bool:
        if self.modal is not None:
            return True
        k, mods = e.key(), e.modifiers()
        if k == Qt.Key.Key_Tab:
            return not (mods & Qt.KeyboardModifier.ShiftModifier)
        if k == Qt.Key.Key_Z:
            return mods == Qt.KeyboardModifier.AltModifier  # Alt+Z X-ray; plain Z stays the shading pie
        if k == Qt.Key.Key_C and mods & Qt.KeyboardModifier.ControlModifier:
            return False
        if k not in self.KEYS:
            return False
        # only the combinations _key_press uses: every other one stays the window's (Ctrl+1 workspaces, Ctrl+S...)
        ctrl, shift, alt = bool(mods & Qt.KeyboardModifier.ControlModifier), bool(mods & Qt.KeyboardModifier.ShiftModifier), bool(mods & Qt.KeyboardModifier.AltModifier)
        if ctrl + shift + alt > 1:
            return False
        if ctrl:
            return k in (Qt.Key.Key_B, Qt.Key.Key_R, Qt.Key.Key_L, Qt.Key.Key_Plus, Qt.Key.Key_Equal, Qt.Key.Key_Minus,
                         Qt.Key.Key_X, Qt.Key.Key_E)  # fmt: skip
        if shift:
            return k in (Qt.Key.Key_S, Qt.Key.Key_G, Qt.Key.Key_H, Qt.Key.Key_E, Qt.Key.Key_O)
        if alt:
            return k in (Qt.Key.Key_A, Qt.Key.Key_H, Qt.Key.Key_E)
        return k not in (Qt.Key.Key_Plus, Qt.Key.Key_Equal, Qt.Key.Key_Minus)

    def _key_press(self, e) -> bool:
        if self.modal is not None:
            return self.modal_key(e)
        if self._drag is not None and e.key() == Qt.Key.Key_Escape:
            self._drag = None
            self._repaint()
            return True
        if self.drag_tool == "paint" and e.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.drag_tool = "box"
            self._repaint()
            self.win.notice("Paint select off", 1500)
            return True
        if not self._handles_key(e):
            return False
        k, mods = e.key(), e.modifiers()
        ctrl, shift, alt = bool(mods & Qt.KeyboardModifier.ControlModifier), bool(mods & Qt.KeyboardModifier.ShiftModifier), bool(mods & Qt.KeyboardModifier.AltModifier)
        if k == Qt.Key.Key_Tab:
            if ctrl:
                self.show_pie()
            else:
                self.set_mode("object")
            return True
        if k in SELECT_KEYS and not ctrl:
            self.set_select_mode(SELECT_KEYS[k])
            return True
        if k == Qt.Key.Key_G and shift:
            self.similar_menu()
        elif k == Qt.Key.Key_G and not ctrl:
            self.start("move")
        elif k == Qt.Key.Key_R and ctrl:
            self.start("loopcut")
        elif k == Qt.Key.Key_R:
            self.start("rotate")
        elif k == Qt.Key.Key_S and shift:
            self.snap_pie()
        elif k == Qt.Key.Key_S:
            self.start("scale")
        elif k == Qt.Key.Key_E and ctrl:
            self.edge_pie()
        elif k == Qt.Key.Key_E and shift:
            self.start("crease")
        elif k == Qt.Key.Key_E and alt:
            self.extrude_pie()
        elif k == Qt.Key.Key_E:
            self.start("extrude")
        elif k == Qt.Key.Key_K:
            self.start("knife")
        elif k == Qt.Key.Key_M:
            self.merge_pie()
        elif k == Qt.Key.Key_O:
            self.toggle_proportional(cycle=shift)

        elif k == Qt.Key.Key_I:
            self.start("inset")
        elif k == Qt.Key.Key_B and ctrl:
            self.start("bevel")
        elif k == Qt.Key.Key_B:
            self.drag_tool = "box"
            self.win.notice("Box select: drag", 1500)
        elif k == Qt.Key.Key_A and alt:
            self.select([])
        elif k == Qt.Key.Key_A:
            self.run_select("all")
        elif k == Qt.Key.Key_H and alt:
            self.unhide()
        elif k == Qt.Key.Key_H:
            self.hide_selected(unselected=shift)
        elif k == Qt.Key.Key_L and ctrl:
            self.run_select("linked")
        elif k == Qt.Key.Key_L:
            pos = QPointF(self.view.mapFromGlobal(self.view.cursor().pos()))
            name = self.feature_at(pos)
            if name is not None:
                self.select([name], "add")
                self.run_select("linked")
        elif k == Qt.Key.Key_G and ctrl:
            return False
        elif k == Qt.Key.Key_V:
            self.one_key("rip")
        elif k == Qt.Key.Key_F:
            self.one_key("fill")
        elif k == Qt.Key.Key_X and ctrl:
            self.one_key("dissolve")
        elif k in (Qt.Key.Key_X, Qt.Key.Key_Delete):
            self.one_key("delete")
        elif k == Qt.Key.Key_W:
            self.drag_tool = DRAG_TOOLS[(DRAG_TOOLS.index(self.drag_tool) + 1) % len(DRAG_TOOLS)]
            self.win.notice(f"Drag selects with a {self.drag_tool}" + (" (Ctrl+wheel: size, Esc ends)"
                            if self.drag_tool == "paint" else ""), 2500)  # fmt: skip
            self._repaint()
        elif k == Qt.Key.Key_C:
            self.drag_tool = "paint"
            self.win.notice("Paint select: drag over elements (Ctrl+wheel: size; Esc or Return ends)", 3000)
            self._repaint()
        elif k == Qt.Key.Key_Period:
            self.pivot_pie()
        elif k == Qt.Key.Key_Z and alt:
            self.toggle_xray()
        elif k in (Qt.Key.Key_Plus, Qt.Key.Key_Equal) and ctrl:
            self.run_select("grow")
        elif k == Qt.Key.Key_Minus and ctrl:
            self.run_select("shrink")
        else:
            return False
        return True

    def _mouse_press(self, e) -> bool:
        mods = e.modifiers()
        if self.modal is not None:
            if e.button() == Qt.MouseButton.LeftButton and self.modal.kind == "knife":
                self.knife_point(e.position())
                self._repaint()
            elif e.button() == Qt.MouseButton.LeftButton:
                self.modal.cursor = e.position()
                self.confirm()
            elif e.button() == Qt.MouseButton.RightButton:
                if self.modal.kind == "loopcut" and self.modal.stage == 1:  # right-click keeps it centred
                    self.modal.slide = 0.0
                    self.confirm()
                else:
                    self.cancel_modal()
            return True
        if e.button() == Qt.MouseButton.RightButton and mods & Qt.KeyboardModifier.ControlModifier:
            self._drag = ("lasso", e.position(), [e.position()])
            return True
        if e.button() != Qt.MouseButton.LeftButton:
            return False
        if mods & Qt.KeyboardModifier.AltModifier and self.view.nav.get("alt_orbit"):
            self._press = ("alt", e.position(), mods)  # a click selects a loop; a drag still orbits
            return False
        if self.view._handle_at(e.position()) is not None:
            return False
        self.view.setFocus()
        if self.drag_tool == "paint":
            self._drag = ("paint", e.position(), [e.position()])
            self.paint_select(e.position(), remove=bool(mods & Qt.KeyboardModifier.ControlModifier) or self.eraser)
            return True
        self._press = ("click", e.position(), mods)
        return True

    def _mouse_move(self, e) -> bool:
        pos = e.position()
        if self.modal is not None:
            self.modal_move(pos, e.modifiers())
            return True
        if self._drag is not None:
            kind, press, pts = self._drag
            if kind == "paint":
                pts.append(pos)
                self.paint_select(pos, remove=bool(e.modifiers() & Qt.KeyboardModifier.ControlModifier) or self.eraser)
            elif kind == "lasso":
                pts.append(pos)
            else:
                self._drag = ("box", press, [press, QPointF(pos.x(), press.y()), pos, QPointF(press.x(), pos.y())])
            self._repaint()
            return True
        if self._press is not None and self._press[0] == "click":
            press = self._press[1]
            if math.hypot(pos.x() - press.x(), pos.y() - press.y()) > 4:
                tool = "lasso" if self.drag_tool == "lasso" else "box"
                self._drag = (tool, press, [press])
                self._press = ("drag", press, self._press[2])
            return True
        if not e.buttons():
            h = self.feature_at(pos)
            if h != self.hover:
                self.hover = h
                self._repaint()
            if self.drag_tool == "paint":
                self._repaint()
        return False

    def _mouse_release(self, e) -> bool:
        if self._drag is not None:
            kind, press, pts = self._drag
            self._drag = None
            mods = self._press[2] if self._press else e.modifiers()
            self._press = None
            if kind in ("box", "lasso") and len(pts) >= 3:
                self.drag_select(pts, mods)
            self._repaint()
            return True
        if self._press is not None:
            kind, press, mods = self._press
            self._press = None
            moved = math.hypot(e.position().x() - press.x(), e.position().y() - press.y())
            if kind == "alt":
                if moved <= 4:
                    self.click(press, mods)
                return False
            if kind == "click" and moved <= 4:
                self.click(press, mods)
                return True
        return False


def _inside(poly: np.ndarray, x: float, y: float) -> bool:
    """Even-odd point in polygon (screen pixels)."""
    n = len(poly)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi:
            inside = not inside
        j = i
    return inside


def _poly_dist(xy: np.ndarray, x: float, y: float, closed: bool) -> float:
    pts = np.vstack([xy, xy[:1]]) if closed else xy
    best = math.inf
    p = np.array([x, y])
    for a, b in zip(pts[:-1], pts[1:], strict=True):
        ab = b - a
        L2 = float(ab @ ab)
        t = 0.0 if L2 < 1e-9 else float(np.clip((p - a) @ ab / L2, 0.0, 1.0))
        best = min(best, float(np.linalg.norm(p - (a + t * ab))))
    return best
