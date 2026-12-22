# SPDX-License-Identifier: GPL-3.0-or-later
"""Paint mode in the viewport (docs/plans/field-painter.md, UI bible v3: Paint is pure Stage).

Pick Paint on the mode row (or the Paint verb) with a field shown. Drag on the surface to paint: the brush lays
down the channels lit in the Paint box (colour, roughness, metal, height, glow) into the active paint layer, or a
new one. E switches to the eraser, I picks the colour under the cursor, F sets the radius (move, click to keep),
X turns the mirror across X on and off, Tab goes back to Object mode. A pen's pressure scales the radius.

While the stroke is drawn the brush's wet paint is shown along its path over the shot; on release it is one
``paint_stroke`` (or ``paint_erase``) command, one undo step, the same thing an agent sends, and the Field Paint
node re-cooks the tiles. The Paint box on the Stage's right edge holds the brush, the layers and folders, Add,
detail, Export and AI texture (``app/paint_panel.py``).
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPen

from ..paint.commands import PAINT_COMMANDS, PAINT_READS
from ..paint.strokes import TIPS
from .draw_modes import DrawMode
from .sculpt_mode import col

PAINT_NOTE = "Paint · drag on the surface · E eraser · I pick colour · F radius · X mirror · Tab: Object"
TIP_WORDS = {"round": "Round", "square": "Square", "spatter": "Spatter", "grain": "Grain", "chalk": "Chalk"}
CHANNEL_WORDS = {"color": "Colour", "roughness": "Rough", "metal": "Metal", "height": "Height", "emission": "Glow"}
OTHER_EDITS = ("undo", "redo", "set_node_param", "set_node_flag", "delete_node", "connect", "disconnect",
               "load_scene", "new_scene")  # fmt: skip
TRAIL_MAX = 2000  # screen points kept for the wet-paint trail


def layer_key(items: list, path: str) -> tuple | None:
    """What tells a layer apart from the others wherever it moves to: kind, name, its first stroke or its
    channels. None when ``path`` names no layer."""
    ly = None
    for k in path.split("."):
        i = int(k)
        if not 0 <= i < len(items):
            return None
        ly = items[i]
        items = ly.get("layers") or []
    if ly is None:
        return None
    first = (ly.get("strokes") or [{}])[0]
    return (ly.get("kind", "fill"), ly.get("name"), first.get("d64") or str(first.get("dabs")),
            str(sorted((ly.get("channels") or {}).items())))


def flat_rows(items: list, prefix: str = "", depth: int = 0) -> list[dict]:
    """paint_layers' tree as rows, top of the stack first (as the box lists them): path, depth, kind, name,
    opacity, enabled, and a colour chip (the layer's albedo value, if it has one)."""
    rows = []
    for i in range(len(items) - 1, -1, -1):
        ly = items[i]
        path = f"{prefix}{i}"
        kind = ly.get("kind", "fill")
        chip = None
        if kind == "fill":
            v = (ly.get("channels") or {}).get("albedo", {})
            chip = v.get("value") if isinstance(v, dict) else None
        elif kind == "paint":
            for s in reversed(ly.get("strokes") or []):
                a = (s.get("channels") or {}).get("albedo")
                if a is not None and not s.get("erase"):
                    chip = a
                    break
        rows.append({"path": path, "depth": depth, "kind": kind, "name": ly.get("name") or kind.capitalize(),
                     "opacity": float(ly.get("opacity", 1.0)), "enabled": bool(ly.get("enabled", True)),
                     "strokes": len(ly.get("strokes") or []), "ai": (ly.get("meta") or {}).get("made_by") == "ai",
                     "chip": chip})  # fmt: skip
        if kind == "folder":
            rows += flat_rows(ly.get("layers") or [], f"{path}.", depth + 1)
    return rows


class PaintMode(DrawMode):
    """Paint mode's state, keys and strokes; MainWindow owns one (``win.paint_mode``)."""

    KIND = "paint"
    NOTE = PAINT_NOTE
    KEYS = frozenset({Qt.Key.Key_E, Qt.Key.Key_I, Qt.Key.Key_F, Qt.Key.Key_X, Qt.Key.Key_Escape, Qt.Key.Key_N})

    def __init__(self, win):
        super().__init__(win)
        self.tool = "paint"  # paint, erase, pick
        self.color = [0.8, 0.12, 0.08]  # sRGB 0..1
        self.roughness = 0.5
        self.metal = 0.0
        self.height = 0.3  # mm
        self.glow = 4.0  # emission strength
        self.channels = {"color"}  # what the brush lays down
        self.radius_px = 24.0
        self.flow = 1.0
        self.hardness = 0.5
        self.tip = "round"
        self.mirror = ""
        self.layer: str | None = None  # the active layer's path (None: the next stroke makes a paint layer)
        self.node: str | None = None  # the node Paint mode paints (the shown one)
        self.host: str | None = None  # its Field Paint node, once there is one
        self.items: list = []  # paint_layers' tree
        self._key: tuple | None = None  # which layer self.layer points at
        self.rows: list[dict] = []
        self.detail = 0
        self.stroke: dict | None = None  # {points, pressures, screen, radius}
        self.adjust: dict | None = None  # F: {press, start}
        self._own = 0  # paint_stroke / paint_erase commands sent and not back yet

    # -- entering ------------------------------------------------------------------------------------------------
    def enter(self) -> bool:
        n = self.shown()
        if n is None or self.engine.field(self.shape_node(n)) is None:
            self.win.notice("Paint mode paints a field: show a field model, an import or a Character Body first",
                            6000)  # fmt: skip
            return False
        self.node = n
        self.layer = None
        out = super().enter()
        self._show_paint()
        return out

    def leave(self) -> None:
        self.stroke = self.adjust = None
        super().leave()

    def _show_paint(self) -> None:
        """Only the Rendered view draws a field's paint: go there, and stay after (going back to Lit on Tab would
        hide the work just done). Software Vulkan is too slow for it and the dots view has no Rendered: there a
        notice says so."""
        from . import view_modes as VM

        if self.view.shading == "rendered":
            return
        device = getattr(self.view, "device", None) if VM.renderer() is not None else None
        if device is None:
            self.win.notice("This view can't show paint: it needs a graphics card with Vulkan", 6000)
            return
        from .vk.film import software_device

        if software_device(device):
            self.win.notice("Paint shows in the Rendered view (slow without a graphics card)", 6000)
            return
        self.win.set_shading("rendered")

    # -- reading -------------------------------------------------------------------------------------------------
    def refresh(self) -> None:
        if self.active:
            n = self.shown()
            if n is not None:
                self.node = n
            try:
                r: dict = self.engine.paint_layers(self.node) if self.node else {"node": None, "layers": []}
                self.host, self.items = r["node"], r["layers"]
            except Exception:  # noqa: BLE001 - a node that does not paint now: the box says so
                self.host, self.items = None, []
            self.rows = flat_rows(self.items)
            self._follow_layer()
            self.detail = 0
            if self.host:
                self.detail = int(self.engine.scene.graph["nodes"][self.host]["params"].get("detail", 0) or 0)
        super().refresh()

    def _follow_layer(self) -> None:
        """Keep the active layer the same layer after a move, a remove, a folder or an undo shifted the paths."""
        if self.layer is None:
            self._key = None
            return
        if self._key is not None and layer_key(self.items, self.layer) != self._key:
            self.layer = next((r["path"] for r in self.rows if layer_key(self.items, r["path"]) == self._key), None)
        elif layer_key(self.items, self.layer) is None:
            self.layer = None
        self._key = None if self.layer is None else layer_key(self.items, self.layer)

    def summary(self) -> str:
        if self.tool == "pick":
            return "Pick a colour · click on the surface"
        what = "Eraser" if self.tool == "erase" else f"{TIP_WORDS[self.tip]} brush"
        row = self.active_row()
        where = f" · {row['name']}" if row is not None else " · new layer"
        mirror = f" · mirror {self.mirror.upper()}" if self.mirror else ""
        return f"{what}{where}{mirror}"

    def active_row(self) -> dict | None:
        return next((r for r in self.rows if r["path"] == self.layer), None)

    def paint_layer(self) -> str | None:
        """The active layer when strokes can go into it (a paint layer), else None (a new one)."""
        row = self.active_row()
        return row["path"] if row is not None and row["kind"] == "paint" else None

    # -- settings ------------------------------------------------------------------------------------------------
    def set_tool(self, tool: str) -> None:
        if tool in ("paint", "erase", "pick"):
            self.tool = tool
            self.refresh()

    def toggle_channel(self, ch: str) -> None:
        if ch in CHANNEL_WORDS:
            self.channels ^= {ch}
            self.refresh()

    def cycle_tip(self) -> None:
        self.tip = TIPS[(TIPS.index(self.tip) + 1) % len(TIPS)]
        self.refresh()

    def toggle_mirror(self, axis: str = "x") -> None:
        s = set(self.mirror) ^ {axis}
        self.mirror = "".join(a for a in "xyz" if a in s)
        self.win.notice(f"Mirror {', '.join(self.mirror.upper()) or 'off'}", 2500)
        self.refresh()

    def pick_layer(self, path: str | None) -> None:
        self.layer = path
        self._key = None
        self.refresh()

    def set_color(self, rgb) -> None:
        self.color = [float(max(0.0, min(1.0, v))) for v in list(rgb)[:3]]
        self.channels.add("color")
        self.refresh()

    def send(self, command: str, /, **args) -> None:
        """A paint command on the painted node (one undo step)."""
        self.win.send_args(command, {"node": self.node, **args})

    # -- the view ------------------------------------------------------------------------------------------------
    def shape_node(self, n: str | None) -> str | None:
        """The node with ``n``'s shape before any paint. Paint changes no shape, and asking the engine for a painted
        field cooks its paint right here if it is not cooked (or can't be): on the window's thread, on every mouse
        move, that is a frozen window."""
        g = self.engine.scene.graph
        nodes, seen = g.get("nodes", {}), set()
        while n in nodes and n not in seen and nodes[n]["type"] == "field_paint":
            seen.add(n)
            n = next((lk["from"] for lk in g.get("links", []) if lk["to"] == n and lk.get("in", "field") == "field"),
                     None)  # fmt: skip
        return n if n in nodes else None

    def surface(self, pos: QPointF, field_node: str | None) -> np.ndarray | None:
        return super().surface(pos, self.shape_node(field_node))

    def _scale(self) -> float:
        v = self.view
        return 0.5 * max(1, v.height()) / math.tan(0.5 * v.camera.fov)

    def world_radius(self, at: np.ndarray) -> float:
        z = float((np.asarray(at) - self.view.camera.eye()) @ self.view.camera.basis()[0])
        return max(self.radius_px * max(z, 1e-4) / self._scale(), 1e-5)

    def pick_colour(self, pos: QPointF) -> bool:
        p = self.surface(pos, self.node)
        if p is None:
            return False
        from ..core.import_nodes import store_of

        try:
            st = store_of(self.engine.field(self.host or self.node))
            c = np.asarray(st.sample("colour", p[None]), np.float64).reshape(-1)[:3]
        except Exception:  # noqa: BLE001 - no painted tiles there yet
            self.win.notice("No paint there to pick yet", 3000)
            return True
        if c.max(initial=0.0) > 1.5:
            c = c / 255.0
        self.set_color(c)
        self.win.notice(f"Picked #{''.join(f'{round(v * 255):02X}' for v in self.color)}", 3000)
        return True

    # -- strokes -------------------------------------------------------------------------------------------------
    @staticmethod
    def _pressure(e) -> float:
        try:
            pr = float(e.points()[0].pressure())
        except Exception:  # noqa: BLE001 - a plain mouse event
            return 1.0
        return pr if 0.0 < pr <= 1.0 else 1.0

    def press(self, pos: QPointF) -> bool:
        if self.adjust is not None:
            self.adjust = None
            self.refresh()
            return True
        if self.tool == "pick":
            return self.pick_colour(pos)
        p = self.surface(pos, self.node)
        if p is None:
            return False  # empty space: the view orbits as usual
        self.stroke = {"points": [p], "pressures": [1.0], "screen": [QPointF(pos)], "radius": self.world_radius(p)}
        self.drag = {"stroke": True}
        return True

    def move(self, pos: QPointF) -> bool:
        s = self.stroke
        if s is None:
            return False
        last = s["screen"][-1]
        if math.hypot(pos.x() - last.x(), pos.y() - last.y()) < max(2.0, 0.15 * self.radius_px):
            return True  # dabs every ~quarter radius: closer mouse moves add nothing
        p = self.surface(pos, self.node)
        if p is None:
            return True
        s["points"].append(p)
        s["pressures"].append(1.0)
        if len(s["screen"]) < TRAIL_MAX:
            s["screen"].append(QPointF(pos))
        return True

    def release(self, pos: QPointF) -> bool:  # noqa: ARG002
        s, self.stroke, self.drag = self.stroke, None, None
        if s is None:
            return False
        self.finish(s)
        return True

    def stroke_args(self, s: dict) -> dict:
        """paint_stroke's (or paint_erase's) arguments for stroke ``s``."""
        pts = [[round(float(v), 6) for v in q] for q in s["points"]]
        args: dict = {"points": pts, "radius": round(float(s["radius"]), 6), "hardness": round(self.hardness, 3),
                      "flow": round(self.flow, 3), "tip": self.tip}  # fmt: skip
        if self.mirror:
            args["mirror"] = self.mirror
        if self.tool == "erase":
            args["layer"] = self.paint_layer()
            chans = sorted(c if c != "color" else "albedo" for c in self.channels)
            if chans and len(chans) < len(CHANNEL_WORDS):
                args["channels"] = chans
            return args
        if len(pts) > 1 and any(pr < 1.0 for pr in s["pressures"]):
            args["pressure"] = [round(float(v), 3) for v in s["pressures"]]
        if self.paint_layer() is not None:
            args["layer"] = self.paint_layer()
        if "color" in self.channels:
            args["color"] = [round(v, 4) for v in self.color]
        if "roughness" in self.channels:
            args["roughness"] = round(self.roughness, 3)
        if "metal" in self.channels:
            args["metal"] = round(self.metal, 3)
        extra = {}
        if "height" in self.channels:
            extra["height"] = round(self.height, 3)
        if "emission" in self.channels:
            args["emission"] = [round(v, 4) for v in self.color]
            extra["emission_strength"] = round(self.glow, 3)
        if extra:
            args["channels"] = extra
        return args

    def finish(self, s: dict) -> None:
        if self.tool == "erase" and self.paint_layer() is None:
            self.win.notice("The eraser works on a paint layer: pick one in the Paint box", 5000)
            return
        if self.tool == "paint" and not self.channels:
            self.win.notice("Light a channel to paint in the Paint box (Colour, Rough, Metal, Height, Glow)", 5000)
            return
        args = self.stroke_args(s)
        self._own += 1
        self.send("paint_erase" if self.tool == "erase" else "paint_stroke", **args)

    # -- commands back ------------------------------------------------------------------------------------------
    def on_done(self, name: str, result) -> None:
        if name in ("paint_stroke", "paint_erase") and self._own > 0:
            self._own -= 1
            if isinstance(result, dict) and result.get("index") is not None:
                self.layer = str(result["index"])
                self._key = None
        if not self.active:
            return
        if name == "paint_set_layer":  # its content changed in place: the path still says which layer it is
            self._key = None
        if name in PAINT_COMMANDS and name not in PAINT_READS or name in OTHER_EDITS:
            if self.shown() is None:
                self.win.edit_mode.set_mode("object")
                return
            self.refresh()

    def on_failed(self, message: str) -> None:
        head = message.split(":", 1)[0]
        if head in ("paint_stroke", "paint_erase") and self._own > 0:
            self._own -= 1
        if self.active and head in PAINT_COMMANDS:
            self.win.notice(message.split(":", 1)[-1].strip(), 6000)

    # -- keys ----------------------------------------------------------------------------------------------------
    def key(self, k, shift: bool) -> None:  # noqa: ARG002
        if k == Qt.Key.Key_Escape:
            if self.adjust is not None:
                self.radius_px = self.adjust["start"]
                self.adjust = None
            self.stroke = self.drag = None
            if self.tool != "paint":
                self.tool = "paint"
            self.refresh()
        elif k == Qt.Key.Key_E:
            self.set_tool("paint" if self.tool == "erase" else "erase")
        elif k == Qt.Key.Key_I:
            self.set_tool("paint" if self.tool == "pick" else "pick")
        elif k == Qt.Key.Key_F:
            at = self.hover or QPointF(self.view.width() / 2, self.view.height() / 2)
            self.adjust = {"press": QPointF(at), "start": self.radius_px}
            self.drag = {"adjust": True}
        elif k == Qt.Key.Key_X:
            self.toggle_mirror("x")
        elif k == Qt.Key.Key_N:
            self.pick_layer(None)
            self.win.notice("The next stroke starts a new paint layer", 2500)

    def eventFilter(self, obj, e) -> bool:
        from PySide6.QtCore import QEvent

        if obj is self.view and self.active and e.type() == QEvent.Type.MouseMove and self.adjust is not None:
            pos = e.position()
            self.hover = pos
            a = self.adjust["press"]
            self.radius_px = float(np.clip(math.hypot(pos.x() - a.x(), pos.y() - a.y()), 2.0, 600.0))
            if self.overlay is not None:
                self.overlay.update()
            return True
        if obj is self.view and self.active and e.type() == QEvent.Type.MouseButtonPress and \
                e.button() == Qt.MouseButton.LeftButton and self.stroke is None and self.tool == "paint":
            out = super().eventFilter(obj, e)
            if self.stroke is not None:
                self.stroke["pressures"][0] = self._pressure(e)
            return out
        if obj is self.view and self.active and e.type() == QEvent.Type.MouseMove and self.stroke is not None:
            n = len(self.stroke["points"])
            out = super().eventFilter(obj, e)
            if len(self.stroke["points"]) > n:
                self.stroke["pressures"][-1] = self._pressure(e)
            return out
        return super().eventFilter(obj, e)

    # -- drawing -------------------------------------------------------------------------------------------------
    def brush_colour(self, alpha: float = 1.0) -> QColor:
        if self.tool == "erase":
            return col("text.hi", alpha)
        c = QColor.fromRgbF(*self.color)
        c.setAlphaF(alpha)
        return c

    def paint(self, p: QPainter, w: int, h: int) -> None:
        super().paint(p, w, h)
        s = self.stroke
        if s is not None and len(s["screen"]) > 0:  # the wet paint along the path, at the brush's width
            pen = QPen(self.brush_colour(0.55 * self.flow if self.tool == "paint" else 0.25), 2 * self.radius_px)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            pts = s["screen"]
            if len(pts) == 1:
                p.drawPoint(pts[0])
            for a, b in zip(pts[:-1], pts[1:], strict=True):
                p.drawLine(a, b)
        at = self.adjust["press"] if self.adjust is not None else self.hover
        if at is None:
            return
        if self.tool == "pick":
            self.label(p, "Pick colour", at + QPointF(12, 12))
            return
        r = self.radius_px
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(col("edit.keyline", 0.67), 3))
        p.drawEllipse(at, r, r)
        p.setPen(QPen(self.brush_colour(0.95), 1.6))
        p.drawEllipse(at, r, r)
        p.setPen(QPen(col("text.hi", 0.5), 1.0, Qt.PenStyle.DashLine))
        p.drawEllipse(at, r * self.hardness, r * self.hardness)  # the hardness cue: the inner ring
        word = "Eraser" if self.tool == "erase" else TIP_WORDS[self.tip]
        if self.adjust is not None:
            word = f"Radius {self.radius_px:.0f} px"
        self.label(p, word, at + QPointF(r * 0.72, r * 0.72))
        if self.mirror and "x" in self.mirror:  # the mirror image's ring, across the field's centre plane
            base = self.shape_node(self.node)
            f = self.engine.field(base) if base else None
            hw = self.surface(at, self.node) if f is not None and self.stroke is None else None
            if f is not None and hw is not None:
                lo, hi = (np.asarray(b, float) for b in f.bounds())
                q = hw.copy()
                q[0] = (lo[0] + hi[0]) - q[0]
                xy, z = self.project(q[None])
                if z[0] > 0:
                    p.setPen(QPen(col("text.hi", 0.45), 1.0, Qt.PenStyle.DashLine))
                    p.drawEllipse(QPointF(xy[0, 0], xy[0, 1]), r * 0.6, r * 0.6)

    def describe(self) -> dict:
        return {"active": self.active, "node": self.node, "host": self.host, "tool": self.tool, "tip": self.tip,
                "color": self.color, "channels": sorted(self.channels), "radius_px": self.radius_px,
                "flow": self.flow, "hardness": self.hardness, "mirror": self.mirror, "layer": self.layer,
                "rows": self.rows, "detail": self.detail}  # fmt: skip


def _srgb_chip(chip) -> QColor | None:
    """A layer's colour chip (its albedo, linear ACEScg as layers store it) as the QColor it looks like; None for
    none."""
    if chip is None:
        return None
    from splatchar.paint.colors import acescg_to_srgb

    try:
        v = [float(x) for x in (chip if isinstance(chip, (list, tuple)) else [chip] * 3)][:3]
    except (TypeError, ValueError):
        return None
    return QColor.fromRgbF(*[max(0.0, min(1.0, float(x))) for x in np.ravel(acescg_to_srgb(np.array([v])))])

