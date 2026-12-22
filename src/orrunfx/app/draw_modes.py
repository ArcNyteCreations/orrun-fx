# SPDX-License-Identifier: GPL-3.0-or-later
"""Curve mode and Retopo mode: two drawing modes on the mode row beside Edit and Sculpt (docs/CURVES.md,
docs/UV_RETOPO.md).

Curve mode draws and edits a Field Spline: click to add points (on a field's surface, or on the plane facing the
view through the last point), drag a point or a handle to move it, E extrudes from the picked end, S subdivides,
X deletes, C closes, V cycles the handle type, R reverses, T switches Bezier / poly.

Retopo mode draws a quad cage on the shown field: four clicks on the surface make a quad (corners within a few
pixels of a cage vertex reuse it), drag a vertex to move it, X deletes the face under the cursor, R relaxes, M
mirrors across X, U opens the UV layout of the Field Quad Remesh in the scene.

Both send commands only (curve_* / retopo_* / uv_report), so an agent sees and undoes the same edits. Their boxes
are glass panels on the Stage's right edge, as in Sculpt mode (UI bible: Sculpt and Model are pure Stage).
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from .sculpt_mode import col, hit
from .stage.components import GlassFrame, StageButton, ui_font
from .theme import TOKENS

CURVE_NOTE = ("Curve · click to add points · drag points and handles · E extrude · S subdivide · X delete · "
              "C close · V handle type · R reverse · T Bezier/poly · Tab: Object")  # fmt: skip
RETOPO_NOTE = ("Retopo · four clicks on the surface make a quad · drag a corner to move it · X delete face · "
               "R relax · M mirror X · U UV layout · Tab: Object")  # fmt: skip
PICK_PX = 10.0  # a click this close to a point picks it
HANDLE_TYPES = ("auto", "vector", "aligned", "free")


class DrawOverlay(QWidget):
    def __init__(self, viewport: QWidget, mode):
        super().__init__(viewport)
        self.setObjectName(f"{mode.KIND}Overlay")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.mode = mode
        self.hide()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        try:
            self.mode.paint(p, self.width(), self.height())
        finally:
            p.end()


class DrawMode(QObject):
    """What Curve and Retopo mode share: the overlay, the event filter, rays and projection."""

    KIND = ""
    NOTE = ""
    KEYS: frozenset = frozenset()
    changed = Signal()

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.active = False
        self.overlay: DrawOverlay | None = None
        self.hover: QPointF | None = None
        self.drag: dict | None = None
        self.panel = None
        self._note_before: str | None = None

    @property
    def view(self):
        return self.win.viewport

    @property
    def engine(self):
        return self.win.engine

    def attach(self) -> None:
        self.overlay = DrawOverlay(self.view, self)
        self.view.installEventFilter(self)
        prev = self.view.on_painted

        def painted(prev=prev):
            if prev is not None:
                prev()
            if self.active and self.overlay is not None:
                self.overlay.setGeometry(self.view.rect())
                self.overlay.update()

        self.view.on_painted = painted

    def shown(self) -> str | None:
        g = self.engine.scene.graph
        n = g.get("display")
        return n if n in g.get("nodes", {}) else None

    def ntype(self, n: str | None) -> str:
        return self.engine.scene.graph["nodes"][n]["type"] if n else ""

    # -- entering and leaving ------------------------------------------------------------------------------------
    def enter(self) -> bool:
        self.active = True
        if self.overlay is not None:
            self.overlay.setGeometry(self.view.rect())
            self.overlay.show()
            self.overlay.raise_()
        self.view.setFocus()
        self.view.setMouseTracking(True)
        st = getattr(self.win, "stage", None)
        if st is not None and self._note_before is None:
            self._note_before = st._note
            st.set_note(self.NOTE)
        self.refresh()
        return True

    def leave(self) -> None:
        self.active = False
        self.drag = self.hover = None
        if self.overlay is not None:
            self.overlay.hide()
        st = getattr(self.win, "stage", None)
        if st is not None and self._note_before is not None:
            now = getattr(self.win, "stage_note", None)  # as it is now: the scene may have changed since entering
            st.set_note(now() if now is not None else self._note_before)
            self._note_before = None
        if self.panel is not None:
            self.panel.hide()

    def refresh(self) -> None:
        st = getattr(self.win, "stage", None)
        if st is not None and self.active:
            st.set_mode(self.KIND, f"{self.KIND.capitalize()} · {self.summary()}")
        if self.panel is not None and self.active:
            self.panel.sync()
        if self.overlay is not None:
            self.overlay.update()
        self.changed.emit()

    def summary(self) -> str:
        return ""

    # -- geometry ------------------------------------------------------------------------------------------------
    def project(self, pts) -> tuple[np.ndarray, np.ndarray]:
        v = self.view
        pts = np.asarray(pts, float).reshape(-1, 3)
        if len(pts) == 0:
            return np.zeros((0, 2)), np.zeros(0)
        return v.camera.project(pts, max(1, v.width()), max(1, v.height()))

    def surface(self, pos: QPointF, field_node: str | None) -> np.ndarray | None:
        f = self.engine.field(field_node) if field_node else None
        if f is None:
            return None
        o, d = self.view._ray(pos)
        try:
            return hit(f, np.asarray(o, float), np.asarray(d, float))
        except Exception:  # noqa: BLE001 - a field mid-edit
            return None

    def on_plane(self, pos: QPointF, through) -> np.ndarray:
        o, d = (np.asarray(v, float) for v in self.view._ray(pos))
        n = np.asarray(self.view.camera.basis()[0], float)
        t = float((np.asarray(through, float) - o) @ n) / max(float(d @ n), 1e-9)
        return o + t * d

    def nearest(self, pos: QPointF, pts) -> int | None:
        xy, z = self.project(pts)
        if len(xy) == 0:
            return None
        d = np.hypot(xy[:, 0] - pos.x(), xy[:, 1] - pos.y())
        d[z <= 0] = np.inf
        i = int(np.argmin(d))
        return i if d[i] <= PICK_PX else None

    def label(self, p: QPainter, text: str, at: QPointF) -> None:
        p.setFont(ui_font("size.xs"))
        fm = p.fontMetrics()
        r = QRectF(at.x(), at.y(), fm.horizontalAdvance(text) + 10, fm.height() + 4)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(col("edit.keyline", 0.8))
        p.drawRoundedRect(r, 3, 3)
        p.setPen(col("text.hi"))
        p.drawText(r.adjusted(5, 2, -5, -2), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)

    def dot(self, p: QPainter, c: QPointF, picked: bool, r: float = 4.0) -> None:
        p.setPen(QPen(col("edit.keyline", 0.85), 3))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(c, r, r)
        p.setPen(QPen(col("edit.select" if picked else "text.hi", 0.95), 1.6))
        p.setBrush(col("edit.select", 0.9) if picked else Qt.BrushStyle.NoBrush)
        p.drawEllipse(c, r, r)

    def lines(self, p: QPainter, xy: np.ndarray, z: np.ndarray, closed: bool, key: str, alpha: float) -> None:
        n = len(xy)
        segs = n if closed else n - 1
        for width, colour in ((3.0, col("edit.keyline", 0.7)), (1.4, col(key, alpha))):
            p.setPen(QPen(colour, width))
            for i in range(max(segs, 0)):
                j = (i + 1) % n
                if z[i] > 0 and z[j] > 0:
                    p.drawLine(QPointF(*xy[i]), QPointF(*xy[j]))

    # -- events --------------------------------------------------------------------------------------------------
    def eventFilter(self, obj, e) -> bool:
        if obj is not self.view or not self.active:
            return False
        t = e.type()
        if t == QEvent.Type.ShortcutOverride:
            if self._ours(e):
                e.accept()
                return True
            return False
        if t == QEvent.Type.KeyPress:
            if not self._ours(e):
                return False
            if e.key() == Qt.Key.Key_Tab:
                self.win.edit_mode.set_mode("object")
            else:
                self.key(e.key(), bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier))
            if self.overlay is not None:
                self.overlay.update()
            return True
        if t == QEvent.Type.MouseButtonPress and e.button() == Qt.MouseButton.LeftButton:
            if e.modifiers() & Qt.KeyboardModifier.AltModifier:
                return False  # Alt-drag orbits, as everywhere
            return self.press(e.position())
        if t == QEvent.Type.MouseMove:
            self.hover = e.position()
            out = self.move(e.position()) if self.drag is not None else False
            if self.overlay is not None:
                self.overlay.update()
            return out
        if t == QEvent.Type.MouseButtonRelease and e.button() == Qt.MouseButton.LeftButton:
            if self.drag is None:
                return False
            return self.release(e.position())
        if t == QEvent.Type.Resize and self.overlay is not None:
            self.overlay.setGeometry(self.view.rect())
        return False

    def _ours(self, e) -> bool:
        mods = e.modifiers()
        if mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier):
            return False
        return e.key() in self.KEYS or e.key() == Qt.Key.Key_Tab

    def key(self, k, shift: bool) -> None:  # noqa: ARG002 - the modes override it
        return

    def press(self, pos: QPointF) -> bool:  # noqa: ARG002
        return False

    def move(self, pos: QPointF) -> bool:  # noqa: ARG002
        return False

    def release(self, pos: QPointF) -> bool:  # noqa: ARG002
        return False

    def paint(self, p: QPainter, w: int, h: int) -> None:
        p.setPen(QPen(col("edit.select", 0.55), 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(QRectF(1, 1, w - 2, h - 2))

    def on_done(self, name: str, result) -> None:  # noqa: ARG002
        if self.active:
            self.refresh()

    def on_failed(self, message: str) -> None:
        if self.active:
            self.win.notice(message.split(":", 1)[-1].strip(), 6000)


def _no_curve() -> dict[str, Any]:
    return {"points": [], "type": "bezier", "cyclic": False, "length": 0.0}


# -- Curve mode -------------------------------------------------------------------------------------------------
class CurveMode(DrawMode):
    """Curve mode's state: the Field Spline being edited, the picked points; MainWindow owns one."""

    KIND = "curve"
    NOTE = CURVE_NOTE
    KEYS = frozenset({Qt.Key.Key_E, Qt.Key.Key_S, Qt.Key.Key_X, Qt.Key.Key_Delete, Qt.Key.Key_C, Qt.Key.Key_V,
                      Qt.Key.Key_R, Qt.Key.Key_T, Qt.Key.Key_Escape, Qt.Key.Key_A})  # fmt: skip

    def __init__(self, win):
        super().__init__(win)
        self.curve: str | None = None  # the Field Spline being edited
        self.target: str | None = None  # the field clicks land on (the one shown when the mode was entered)
        self.data: dict[str, Any] = _no_curve()
        self.picked: list[int] = []
        self.pending: np.ndarray | None = None  # the first click of a new curve

    def enter(self) -> bool:
        n = self.shown()
        if self.ntype(n) == "field_spline":
            self.curve = n
        else:
            self.curve = None
            self.target = n if n and self.engine.field(n) is not None else None
        self.picked, self.pending = [], None
        super().enter()
        self.win.notice(CURVE_NOTE, 5000)
        return True

    def refresh(self) -> None:
        if self.curve is not None and self.curve in self.engine.scene.graph.get("nodes", {}):
            try:
                self.data = self.engine.curve_points(self.curve)
            except Exception:  # noqa: BLE001 - a node mid-edit
                pass
        elif self.curve is not None:
            self.curve, self.data = None, _no_curve()
        n = len(self.data["points"])
        self.picked = [i for i in self.picked if i < n]
        super().refresh()

    def summary(self) -> str:
        if self.curve is None:
            return "click twice to start a curve" if self.pending is None else "click the second point"
        n = len(self.data["points"])
        closed = " · closed" if self.data["cyclic"] else ""
        return f"{self.curve} · {n} points · {self.data['length'] * 100:.1f} cm{closed}"

    def cos(self) -> np.ndarray:
        return np.asarray([p["co"] for p in self.data["points"]], float).reshape(-1, 3)

    def where(self, pos: QPointF) -> list:
        """The point a click means: on the target field's surface, else on the view plane through the last point
        (or the scene's centre)."""
        p = self.surface(pos, self.target)
        if p is None:
            pts = self.cos()
            ref = (
                pts[self.picked[-1]]
                if self.picked
                else (pts[-1] if len(pts) else (self.pending if self.pending is not None else np.zeros(3)))
            )
            p = self.on_plane(pos, ref)
        return [round(float(v), 6) for v in p]

    def send(self, op: str, **args) -> None:
        if self.curve is None:
            return
        self.win.send_args("curve_edit", {"node": self.curve, "op": op, **args})

    def handle_at(self, pos: QPointF) -> tuple[int, str] | None:
        pts = self.data["points"]
        if self.data["type"] != "bezier":
            return None
        for i in self.picked:
            for side in ("left", "right"):
                if self.nearest(pos, [pts[i][side]]) is not None:
                    return i, side
        return None

    # -- events --------------------------------------------------------------------------------------------------
    def press(self, pos: QPointF) -> bool:
        h = self.handle_at(pos)
        if h is not None:
            self.drag = {"index": h[0], "side": h[1], "moved": False}
            return True
        i = self.nearest(pos, self.cos())
        if i is not None:
            self.picked = [i]
            self.drag = {"index": i, "side": "co", "moved": False}
            self.refresh()
            return True
        co = self.where(pos)
        if self.curve is None:
            if self.pending is None:
                self.pending = np.asarray(co)
                self.refresh()
            else:
                self.win.send_args("curve_new", {"name": "curve", "points": [list(self.pending), co],
                                                 "radius": self._radius()})  # fmt: skip
                self.pending = None
                self._adopt = True
            return True
        n = len(self.data["points"])
        if self.picked and self.picked[-1] == 0 and n > 1:
            self.send("extrude", end=0, co=co)
            self.picked = [0]
        else:
            self.send("extrude", end=-1, co=co)
            self.picked = [n]
        return True

    def move(self, pos: QPointF) -> bool:
        d = self.drag
        if d is None:
            return False
        d["moved"] = True
        d["to"] = (
            self.where(pos)
            if d["side"] == "co"
            else [round(float(v), 6) for v in self.on_plane(pos, self.data["points"][d["index"]][d["side"]])]
        )
        return True

    def release(self, pos: QPointF) -> bool:  # noqa: ARG002
        d, self.drag = self.drag, None
        if d is None or not d["moved"] or "to" not in d:
            return True
        if d["side"] == "co":
            self.send("move", indices=[d["index"]], co=d["to"])
        else:
            self.send("move", indices=[d["index"]], **{d["side"]: d["to"]})
        return True

    def key(self, k, shift: bool) -> None:
        n = len(self.data["points"])
        if k == Qt.Key.Key_Escape:
            self.picked, self.pending = [], None
        elif k == Qt.Key.Key_A:
            self.picked = [] if len(self.picked) == n else list(range(n))
        elif k == Qt.Key.Key_E and self.hover is not None and self.curve is not None:
            end = 0 if self.picked and self.picked[-1] == 0 and n > 1 else -1
            self.send("extrude", end=end, co=self.where(self.hover))
            self.picked = [0 if end == 0 else n]
        elif k == Qt.Key.Key_S and len(self.picked) >= 2:
            self.send("subdivide", indices=sorted(self.picked))
        elif k in (Qt.Key.Key_X, Qt.Key.Key_Delete) and self.picked and n - len(self.picked) >= 2:
            self.send("delete", indices=sorted(self.picked))
            self.picked = []
        elif k == Qt.Key.Key_C:
            self.send("cyclic")
        elif k == Qt.Key.Key_V and self.picked:
            cur = self.data["points"][self.picked[0]].get("handle_left", "auto")
            nxt = HANDLE_TYPES[(HANDLE_TYPES.index(cur) + (len(HANDLE_TYPES) - 1 if shift else 1)) % len(HANDLE_TYPES)] \
                if cur in HANDLE_TYPES else "auto"  # fmt: skip
            self.send("handle", indices=self.picked, handle=nxt)
        elif k == Qt.Key.Key_R:
            self.send("reverse")
            self.picked = [n - 1 - i for i in self.picked]
        elif k == Qt.Key.Key_T:
            self.send("type", kind="poly" if self.data["type"] == "bezier" else "bezier")
        self.refresh()

    def _radius(self) -> float:
        if self.target:
            f = self.engine.field(self.target)
            if f is not None:
                lo, hi = (np.asarray(v, float) for v in f.bounds())
                return round(float(np.max(hi - lo)) * 0.03, 5)
        return 0.01

    def on_done(self, name: str, result) -> None:
        if name == "curve_new" and getattr(self, "_adopt", False) and isinstance(result, dict):
            self._adopt = False
            self.curve = result.get("node")
            self.picked = [1]
        if name in ("undo", "redo") and self.curve not in self.engine.scene.graph.get("nodes", {}):
            self.curve = None
        super().on_done(name, result)

    # -- drawing -------------------------------------------------------------------------------------------------
    def paint(self, p: QPainter, w: int, h: int) -> None:
        if not self.active:
            return
        super().paint(p, w, h)
        from ..fields import curves as CV

        pts = self.data["points"]
        if len(pts) > 1:
            line = CV.sample(pts, self.data["cyclic"], self.data["type"], 12)[0]
            xy, z = self.project(line)
            self.lines(p, xy, z, False, "text.hi", 0.9)
        if self.data["type"] == "bezier":
            for i in (i for i in self.picked if i < len(pts)):
                c, lft, rgt = (np.asarray(pts[i][k], float) for k in ("co", "left", "right"))
                xy, z = self.project(np.stack([lft, c, rgt]))
                if (z > 0).all():
                    p.setPen(QPen(col("text.hi", 0.6), 1.0, Qt.PenStyle.DashLine))
                    p.drawLine(QPointF(*xy[0]), QPointF(*xy[1]))
                    p.drawLine(QPointF(*xy[1]), QPointF(*xy[2]))
                    for k in (0, 2):
                        p.setPen(QPen(col("text.hi", 0.9), 1.2))
                        p.setBrush(Qt.BrushStyle.NoBrush)
                        p.drawRect(QRectF(xy[k][0] - 3, xy[k][1] - 3, 6, 6))
        xy, z = self.project(self.cos())
        for i, (c, zz) in enumerate(zip(xy, z, strict=True)):
            if zz > 0:
                self.dot(p, QPointF(*c), i in self.picked)
        if self.pending is not None:
            xy, z = self.project(self.pending[None])
            if z[0] > 0:
                self.dot(p, QPointF(*xy[0]), True)
                if self.hover is not None:
                    p.setPen(QPen(col("text.hi", 0.6), 1.0, Qt.PenStyle.DashLine))
                    p.drawLine(QPointF(*xy[0]), self.hover)
        if self.hover is not None:
            self.label(p, "Curve", self.hover + QPointF(12, 12))

    def describe(self) -> dict:
        return {"active": self.active, "curve": self.curve, "points": len(self.data["points"]),
                "picked": list(self.picked), "type": self.data["type"], "cyclic": self.data["cyclic"],
                "length": round(float(self.data["length"]), 6)}  # fmt: skip


# -- Retopo mode -------------------------------------------------------------------------------------------------
class RetopoMode(DrawMode):
    """Retopo mode's state: the Field Retopo node, its source field, the corners clicked so far."""

    KIND = "retopo"
    NOTE = RETOPO_NOTE
    KEYS = frozenset({Qt.Key.Key_R, Qt.Key.Key_M, Qt.Key.Key_X, Qt.Key.Key_Delete, Qt.Key.Key_U,
                      Qt.Key.Key_Escape, Qt.Key.Key_Backspace})  # fmt: skip

    def __init__(self, win):
        super().__init__(win)
        self.node: str | None = None  # the Field Retopo
        self.source: str | None = None  # its field (kept shown: the cage is drawn over it)
        self.cage: dict = {"verts": [], "faces": [], "mirror": "none"}
        self.clicks: list[list[float]] = []
        self.uv = None  # the UV layout box, made on first use

    def enter(self) -> bool:
        n = self.shown()
        g = self.engine.scene.graph
        if self.ntype(n) == "field_retopo":
            self.node = n
            self.source = next((lk["from"] for lk in g.get("links", []) if lk["to"] == n), None)
        else:
            if n is None or self.engine.field(n) is None:
                self.win.notice("Retopo mode draws on a field: show a field node first", 6000)
                return False
            self.source = n
            self.node = next((lk["to"] for lk in g.get("links", []) if lk["from"] == n
                              and g["nodes"].get(lk["to"], {}).get("type") == "field_retopo"), None)  # fmt: skip
            if self.node is None:
                self.win.send_args("retopo_new", {"source": n, "name": "retopo", "show": False})
                self._adopt = True
        self.clicks = []
        super().enter()
        self.win.notice(RETOPO_NOTE, 5000)
        return True

    def refresh(self) -> None:
        from ..core.retopo_nodes import cage_of

        nodes = self.engine.scene.graph.get("nodes", {})
        if self.node is not None and self.node in nodes:
            prm = nodes[self.node].get("params", {})
            try:
                self.cage = {**cage_of(self.node, prm.get("cage", "")), "mirror": prm.get("mirror", "none")}
            except Exception:  # noqa: BLE001 - a node mid-edit
                pass
        elif self.node is not None:
            self.node, self.cage = None, {"verts": [], "faces": [], "mirror": "none"}
        super().refresh()

    def summary(self) -> str:
        v, f = len(self.cage["verts"]), len(self.cage["faces"])
        mir = f" · mirror {self.cage['mirror'].upper()}" if self.cage.get("mirror", "none") != "none" else ""
        pend = f" · corner {len(self.clicks) + 1} of 4" if self.clicks else ""
        return f"{self.node or 'new cage'} · {f} quads · {v} corners{mir}{pend}"

    def size(self) -> float:
        f = self.engine.field(self.source) if self.source else None
        if f is None:
            return 1.0
        lo, hi = (np.asarray(v, float) for v in f.bounds())
        return float(np.max(hi - lo))

    def send(self, op: str, **args) -> None:
        if self.node is None:
            self.win.notice("The retopo cage is still being made; try again in a moment", 3000)
            return
        self.win.send_args("retopo_edit", {"node": self.node, "op": op, **args})

    def face_at(self, pos: QPointF) -> int | None:
        V = np.asarray(self.cage["verts"], float).reshape(-1, 3)
        F = self.cage["faces"]
        if not F:
            return None
        cen = np.stack([V[list(f)].mean(axis=0) for f in F])
        xy, z = self.project(cen)
        d = np.hypot(xy[:, 0] - pos.x(), xy[:, 1] - pos.y())
        d[z <= 0] = np.inf
        i = int(np.argmin(d))
        return i if d[i] < 40 else None

    def press(self, pos: QPointF) -> bool:
        V = np.asarray(self.cage["verts"], float).reshape(-1, 3)
        i = self.nearest(pos, V)
        if i is not None and not self.clicks:
            self.drag = {"index": i, "moved": False, "pos": pos}  # a drag moves it; a plain click starts a quad
            return True
        return self.corner(pos, i)

    def corner(self, pos: QPointF, i: int | None) -> bool:
        V = np.asarray(self.cage["verts"], float).reshape(-1, 3)
        p = self.surface(pos, self.source)
        if p is None and i is None:
            return True  # off the surface: nothing to draw on
        at = V[i] if i is not None else p
        if at is None:
            return True
        co = [round(float(v), 6) for v in at]
        self.clicks.append(co)
        if len(self.clicks) == 4:
            pts, self.clicks = self.clicks, []
            self.send("quad", points=pts, snap=round(0.01 * self.size(), 6))
        self.refresh()
        return True

    def move(self, pos: QPointF) -> bool:
        if self.drag is None:
            return False
        d0 = self.drag["pos"]
        if not self.drag["moved"] and abs(pos.x() - d0.x()) + abs(pos.y() - d0.y()) < 4:
            return True  # not a drag yet
        p = self.surface(pos, self.source)
        if p is not None:
            self.drag.update(moved=True, to=[round(float(v), 6) for v in p])
        return True

    def release(self, pos: QPointF) -> bool:  # noqa: ARG002
        d, self.drag = self.drag, None
        if d is not None and d["moved"] and "to" in d:
            self.send("move", index=d["index"], co=d["to"])
        elif d is not None and not d["moved"]:
            return self.corner(d["pos"], d["index"])
        return True

    def key(self, k, shift: bool) -> None:  # noqa: ARG002
        if k in (Qt.Key.Key_Escape, Qt.Key.Key_Backspace):
            self.clicks = self.clicks[:-1] if k == Qt.Key.Key_Backspace else []
        elif k == Qt.Key.Key_R:
            self.send("relax", iters=5)
        elif k == Qt.Key.Key_M:
            self.send("mirror", axis="none" if self.cage.get("mirror", "none") == "x" else "x")
        elif k in (Qt.Key.Key_X, Qt.Key.Key_Delete) and self.hover is not None:
            i = self.face_at(self.hover)
            if i is not None:
                self.send("delete", faces=[i])
        elif k == Qt.Key.Key_U:
            self.toggle_uv()
        self.refresh()

    def remesh_node(self) -> str | None:
        """The Field Quad Remesh whose UVs the UV box shows: the shown node if it is one, else the first one fed by
        the source field."""
        g = self.engine.scene.graph
        nodes = g.get("nodes", {})
        n = self.shown()
        if self.ntype(n) == "field_quad_remesh":
            return n
        for lk in g.get("links", []):
            if lk["from"] == self.source and nodes.get(lk["to"], {}).get("type") == "field_quad_remesh":
                return lk["to"]
        return next((k for k, v in nodes.items() if v.get("type") == "field_quad_remesh"), None)

    def toggle_uv(self) -> None:
        if self.uv is None:
            self.uv = UVPanel(self.view, self, getattr(self.win, "stage", None))
        if self.uv.isVisible():
            self.uv.hide()
            return
        self.uv.load(self.remesh_node())

    def leave(self) -> None:
        super().leave()
        self.clicks = []
        if self.uv is not None:
            self.uv.hide()

    def on_done(self, name: str, result) -> None:
        if name == "retopo_new" and getattr(self, "_adopt", False) and isinstance(result, dict):
            self._adopt = False
            self.node = result.get("node")
        super().on_done(name, result)

    def paint(self, p: QPainter, w: int, h: int) -> None:
        if not self.active:
            return
        super().paint(p, w, h)
        V = np.asarray(self.cage["verts"], float).reshape(-1, 3)
        xy, z = self.project(V)
        mirror = self.cage.get("mirror", "none")
        for f in self.cage["faces"]:
            self.lines(p, xy[list(f)], z[list(f)], True, "edit.select", 0.95)
            if mirror in ("x", "y", "z"):
                a = "xyz".index(mirror)
                M = V[list(f)].copy()
                M[:, a] = -M[:, a]
                mx, mz = self.project(M)
                self.lines(p, mx, mz, True, "text.hi", 0.4)
        for c, zz in zip(xy, z, strict=True):
            if zz > 0:
                self.dot(p, QPointF(*c), False, 3.0)
        if self.clicks:
            cx, cz = self.project(self.clicks)
            pts = [QPointF(*c) for c in cx]
            if self.hover is not None:
                pts.append(self.hover)
            p.setPen(QPen(col("edit.select", 0.9), 1.4, Qt.PenStyle.DashLine))
            for a, b in zip(pts[:-1], pts[1:], strict=True):
                p.drawLine(a, b)
            for c in cx:
                self.dot(p, QPointF(*c), True, 3.5)
        if self.hover is not None:
            word = f"Corner {len(self.clicks) + 1} of 4" if self.clicks else "Retopo"
            self.label(p, word, self.hover + QPointF(12, 12))

    def describe(self) -> dict:
        return {"active": self.active, "node": self.node, "source": self.source,
                "verts": len(self.cage["verts"]), "faces": len(self.cage["faces"]),
                "mirror": self.cage.get("mirror", "none"), "clicks": len(self.clicks),
                "uv": None if self.uv is None or not self.uv.isVisible() else self.uv.report}  # fmt: skip


# -- the boxes ----------------------------------------------------------------------------------------------------
def _place_right(box: QWidget, viewport: QWidget, stage, below: QWidget | None = None) -> None:
    if stage is not None:
        free = QRect(QPoint(stage.left_x(), stage.top_y()), QPoint(stage.right_x(), stage.floor_y()))
    else:
        free = viewport.rect().adjusted(8, 8, -8, -8)
    y = free.top() + 8
    if below is not None and below.isVisible():
        y = below.geometry().bottom() + 8
    box.move(free.right() - box.width() - 8, y)
    box.raise_()


def _fit(box: QWidget) -> None:
    lay = box.layout()
    hh = lay.totalHeightForWidth(box.width()) if lay is not None else 0
    if hh > 0 and hh != box.height():
        box.setFixedHeight(hh)


class _Box(GlassFrame):
    def __init__(self, viewport: QWidget, stage, name: str, width: int):
        super().__init__("chrome", viewport)
        self.setObjectName(name)
        self.viewport, self.stage = viewport, stage
        if stage is not None:
            self.backdrop = stage.backdrop
            stage.backdrop.panels.append(self)
        self.setFixedWidth(width)
        lay = QVBoxLayout(self)
        rim = int(TOKENS["rim.width"]) + 3
        lay.setContentsMargins(rim + 4, rim, rim + 4, rim)
        lay.setSpacing(int(TOKENS["space.1"]))
        self.lay = lay

    @staticmethod
    def text(size: str = "size.xs", bold: bool = False) -> QLabel:
        lb = QLabel("")
        lb.setFont(ui_font(size, bold=bold) if bold else ui_font(size))
        lb.setWordWrap(True)
        return lb


class DrawPanel(_Box):
    """The Curve / Retopo mode box: a title, the mode's words and its buttons (each sends one command)."""

    def __init__(self, viewport: QWidget, mode: DrawMode, stage=None, buttons: tuple = ()):
        super().__init__(viewport, stage, f"stage{mode.KIND.capitalize()}Box", 360)
        self.mode = mode
        head = QHBoxLayout()
        self.title = self.text("size.md", bold=True)
        head.addWidget(self.title, 1)
        kind = self.text()
        kind.setText(mode.KIND.capitalize())
        head.addWidget(kind)
        self.lay.addLayout(head)
        self.words = self.text()
        self.lay.addWidget(self.words)
        self.buttons: dict[str, StageButton] = {}
        row = QHBoxLayout()
        for i, (key, word, tip, fn) in enumerate(buttons):
            if i % 3 == 0:
                row = QHBoxLayout()
                row.setSpacing(2)
                self.lay.addLayout(row)
            b = StageButton(word, tip)
            b.setObjectName(f"{mode.KIND}Btn_{key}")
            b.clicked.connect(lambda _=False, f=fn: f())
            row.addWidget(b, 1)
            self.buttons[key] = b
        self.hide()

    def sync(self) -> None:
        m = self.mode
        if not m.active:
            self.hide()
            return
        self.title.setText(getattr(m, "curve", None) or getattr(m, "node", None) or "New")
        self.words.setText(m.summary())
        self.show()
        _fit(self)
        _place_right(self, self.viewport, self.stage)


def curve_panel(viewport, mode: CurveMode, stage=None) -> DrawPanel:
    k = Qt.Key
    buttons = (
        (
            "extrude",
            "Extrude",
            "A new point after the picked end, at the cursor  (E)",
            lambda: mode.key(k.Key_E, False),
        ),
        (
            "subdivide",
            "Subdivide",
            "Split the segments between the picked points  (S)",
            lambda: mode.key(k.Key_S, False),
        ),
        ("delete", "Delete", "Delete the picked points  (X)", lambda: mode.key(k.Key_X, False)),
        ("cyclic", "Close", "Close or open the curve  (C)", lambda: mode.key(k.Key_C, False)),
        (
            "handle",
            "Handles",
            "Cycle the picked points' handle type: auto, vector, aligned, free  (V)",
            lambda: mode.key(k.Key_V, False),
        ),
        ("reverse", "Reverse", "Switch the curve's direction  (R)", lambda: mode.key(k.Key_R, False)),
        ("type", "Bezier/Poly", "Switch between a Bezier and a poly curve  (T)", lambda: mode.key(k.Key_T, False)),
        ("all", "Pick All", "Pick every point, or none  (A)", lambda: mode.key(k.Key_A, False)),
        (
            "snap",
            "Snap",
            "Put the picked points (or all) on the field the mode started on",
            lambda: mode.target and mode.send("snap", indices=mode.picked, target=mode.target),
        ),
    )
    return DrawPanel(viewport, mode, stage, buttons)


def retopo_panel(viewport, mode: RetopoMode, stage=None) -> DrawPanel:
    k = Qt.Key

    def export():
        path = os.path.join(os.path.expanduser("~"), f"{mode.node or 'retopo'}.obj")
        mode.node and mode.win.send_args("retopo_export", {"node": mode.node, "path": path})

    buttons = (
        ("relax", "Relax", "Even out the cage on the surface  (R)", lambda: mode.key(k.Key_R, False)),
        ("mirror", "Mirror X", "Mirror the cage across X  (M)", lambda: mode.key(k.Key_M, False)),
        (
            "merge",
            "Merge",
            "Weld corners closer than 1% of the object",
            lambda: mode.send("merge", distance=round(0.01 * mode.size(), 6)),
        ),
        ("clear", "Clear", "Remove every quad", lambda: mode.send("clear")),
        ("export", "Export OBJ", "Write the cage (quads kept) as OBJ in your home folder", export),
        ("uv", "UV Layout", "Show the UV layout and its checks for the Field Quad Remesh  (U)", mode.toggle_uv),
    )
    return DrawPanel(viewport, mode, stage, buttons)


class UVPanel(_Box):
    """The UV layout box: the charts of a Field Quad Remesh drawn in the unit square, and uv_report's checks
    (stretch, chart count, fill, overlap), in words."""

    SIDE = 220

    def __init__(self, viewport: QWidget, mode: RetopoMode, stage=None):
        super().__init__(viewport, stage, "stageUVBox", self.SIDE + 30)
        self.mode = mode
        self.node: str | None = None
        self.report: dict | None = None
        self.uv = np.zeros((0, 4, 2))
        self.faces = np.zeros((0, 4), np.int64)
        self.title = self.text("size.md", bold=True)
        self.lay.addWidget(self.title)
        self.canvas = _UVCanvas(self)
        self.canvas.setFixedSize(self.SIDE, self.SIDE)
        self.lay.addWidget(self.canvas)
        self.words = self.text()
        self.lay.addWidget(self.words)
        self.hide()

    def load(self, node: str | None) -> None:
        from ..unified import uv as UV

        self.node = node
        self.report, self.uv, self.faces = None, np.zeros((0, 4, 2)), np.zeros((0, 4), np.int64)
        if node is None:
            self.words.setText("No Field Quad Remesh in the scene: add one with UVs on to see its layout")
        else:
            try:
                g = self.mode.engine.geometry(node)
                qm = UV.from_geometry(g) if g is not None else None
                if qm is None:
                    raise ValueError("no UVs: turn UVs on in the Field Quad Remesh")
                self.uv, self.faces = np.asarray(qm.uv, float), np.asarray(qm.F)
                self.report = r = self.mode.engine.uv_report(node)
                self.words.setText(
                    f"{r.get('uv_charts', 0)} charts · fill {100 * r.get('fill', 0):.0f}% · overlap "
                    f"{100 * r.get('overlap', 0):.2f}% · {100 * r.get('uv_stretch_ok', 0):.0f}% within the stretch "
                    "limit")  # fmt: skip
            except Exception as e:  # noqa: BLE001 - say why in words
                self.words.setText(f"{node}: {e}")
        self.title.setText(f"UV · {node}" if node else "UV layout")
        self.show()
        _fit(self)
        panel = self.mode.panel
        _place_right(self, self.viewport, self.stage, below=panel)
        self.canvas.update()


class _UVCanvas(QWidget):
    def __init__(self, panel: UVPanel):
        super().__init__(panel)
        self.panel = panel

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        s = self.width() - 2
        p.setPen(QPen(col("text.hi", 0.35), 1))
        p.setBrush(col("edit.keyline", 0.5))
        p.drawRect(QRectF(1, 1, s, s))
        uv = self.panel.uv
        faces = self.panel.faces
        p.setPen(QPen(col("edit.select", 0.85), 0.8))
        p.setBrush(Qt.BrushStyle.NoBrush)
        for i in range(len(uv)):
            k = 4 if i >= len(faces) or faces[i][3] >= 0 else 3
            pts = [QPointF(1 + s * float(u), 1 + s * (1 - float(v))) for u, v in uv[i, :k]]
            for a, b in zip(pts, pts[1:] + pts[:1], strict=True):
                p.drawLine(a, b)
        p.end()
