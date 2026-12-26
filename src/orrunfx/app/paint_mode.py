# SPDX-License-Identifier: GPL-3.0-or-later
"""Paint mode in the viewport (docs/plans/field-painter.md, UI bible v3: Paint is pure Stage).

Pick Paint on the mode row (or the Paint verb) with a field shown. Drag on the surface to paint: the brush lays
down the channels lit in the Paint box (colour, roughness, metal, height, glow) into the active paint layer, or a
new one. E switches to the eraser, I picks the colour under the cursor, F sets the radius (move, click to keep),
X turns the mirror across X on and off, S is the smudge brush, Tab goes back to Object mode. A pen's pressure scales the radius.

Shift-click draws a straight line from the last stroke's end. Smudge, Soften and Clone move the paint already there
(C, or the first click, sets what Clone copies from). Path lays a brush line through clicked points (Enter or a double
click ends it, Backspace takes the last one back; drag a point of the active path to move it). Fill paints the face or
region under a click. "Steady" makes the brush trail behind the cursor for smooth curves; "Copies" repeats the stroke
round the object's axis.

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

PAINT_NOTE = "Paint · drag on the surface · E eraser · I pick colour · F radius · X mirror · S smudge · Shift-click line · Tab: Object"
TIP_WORDS = {"round": "Round", "square": "Square", "spatter": "Spatter", "grain": "Grain", "chalk": "Chalk"}
CHANNEL_WORDS = {"color": "Colour", "roughness": "Rough", "metal": "Metal", "height": "Height", "emission": "Glow"}
TOOLS = {"paint": "Brush", "erase": "Eraser", "pick": "Pick", "smudge": "Smudge", "soften": "Soften", "clone": "Clone",
         "path": "Path", "fill": "Fill"}
MOVERS = ("smudge", "soften", "clone")  # they move the paint already there
DRAWERS = ("paint", "erase", *MOVERS)  # a drag is a stroke
FILL_BY = {"angle": "Up to a sharp edge", "flat": "One flat face", "connected": "The whole piece"}
OTHER_EDITS = ("undo", "redo", "set_node_param", "set_node_flag", "delete_node", "connect", "disconnect",
               "load_scene", "new_scene")  # fmt: skip
SHOW_PAINT = ("solid", "lit", "rendered")  # the view modes that draw a field's paint
TRAIL_MAX = 2000  # screen points kept for the wet-paint trail


def layer_key(items: list, path: str) -> tuple | None:
    """What tells a layer apart from the others wherever it moves to: kind, name, its first stroke or its
    channels; a layer that is a node, by that node. None when ``path`` names no layer."""
    ly: dict | None = None
    for k in path.split("."):
        i = int(k)
        if not 0 <= i < len(items):
            return None
        ly = items[i]
        items = ly.get("layers") or []
    if ly is None:
        return None
    if ly.get("node"):
        return ("node", ly["node"])
    first = (ly.get("strokes") or [{}])[0]  # an older scene's: data, with no node to go by
    return (ly.get("kind", "fill"), ly.get("name"), first.get("d64") or str(first.get("dabs")),
            str(sorted((ly.get("channels") or {}).items())))


def flat_rows(items: list, prefix: str = "", depth: int = 0) -> list[dict]:
    """paint_layers' tree as rows, top of the stack first (as the box lists them): path, depth, kind, name,
    opacity, enabled, and a colour chip (the layer's albedo value, if it has one)."""
    rows = []
    for i in range(len(items) - 1, -1, -1):  # fmt: skip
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
                     "chip": chip, "path_layer": bool(ly.get("path")), "node": ly.get("node", ""),
                     "masks": len(ly.get("masks") or [])})  # fmt: skip
        if kind == "folder":
            rows += flat_rows(ly.get("layers") or [], f"{path}.", depth + 1)
    return rows


class PaintMode(DrawMode):
    """Paint mode's state, keys and strokes; MainWindow owns one (``win.paint_mode``)."""

    KIND = "paint"
    _shift = False  # Shift was down at the last press
    NOTE = PAINT_NOTE
    KEYS = frozenset({Qt.Key.Key_E, Qt.Key.Key_I, Qt.Key.Key_F, Qt.Key.Key_X, Qt.Key.Key_Escape, Qt.Key.Key_N,
                      Qt.Key.Key_S, Qt.Key.Key_C, Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Backspace})  # fmt: skip

    def __init__(self, win):
        super().__init__(win)
        self.tool = "paint"  # one of TOOLS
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
        self.strength = 0.7  # smudge, soften, clone
        self.steady = 0.0  # px the brush trails behind the cursor
        self.copies = 1.0  # times round the object's up axis
        self.fill_by = "angle"
        self.source: np.ndarray | None = None  # what Clone copies from
        self.last: np.ndarray | None = None  # where the last stroke ended (Shift-click draws from there)
        self.path: list[np.ndarray] = []  # the points of a path being clicked
        self.show, self.show_layer = "picture", ""  # what Field Paint shows (paint_show)
        self.data_layers = False  # an older scene's paint, not nodes yet
        self.layer: str | None = None  # the active layer's path (None: the next stroke makes a paint layer)
        self.node: str | None = None  # the node Paint mode paints (the shown one)
        self.host: str | None = None  # its Field Paint node, once there is one
        self.items: list = []  # paint_layers' tree
        self._key: tuple | None = None  # which layer self.layer points at
        self.rows: list[dict] = []
        self.detail = 0
        self.stroke: dict | None = None  # {points, pressures, screen, radius}
        self.adjust: dict | None = None  # F: {press, start}
        self._sent: list[str | None] = []  # paint_stroke / erase / path sent and not back yet: the shape each one paints
        self._held: list[tuple[str, str, dict]] = []  # (node, command, args) waiting for the layer the stroke before makes
        self._made: dict[str | None, str] = {}  # the layer a stroke made on each shape, for the ones held
        self.waiting = False  # Rendered rests for paint on its way (``wait_for_paint``)
        self.drying: list[dict] = []  # strokes let go of that the view doesn't show yet: their wet paint stays on it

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
        self.path, self.source, self.last = [], None, None
        super().leave()
        self.stop_waiting()

    def can_be_seen(self) -> bool:
        """Whether this computer has a view that draws a field's paint."""
        return getattr(self.view, "device", None) is not None and not getattr(self.view, "field_pass_error", None)

    def why_unseen(self) -> str:
        """Why the paint does not show in the view on screen, or ""."""
        if self.view.shading in SHOW_PAINT and self.can_be_seen():
            return ""
        return ("Your paint is kept, but this view mode doesn't draw it" if self.can_be_seen() else
                "Your paint is kept and shows in renders. This view can't draw it: that needs a graphics card with Vulkan")

    def _show_paint(self) -> None:
        """Solid, Lit and Rendered draw a field's paint, so painting stays in the view you were in; the other modes
        (Wire, Heatmap) go to Lit, as the paint would not show there."""
        if not self.can_be_seen():
            self.win.notice("This view can't show paint: it needs a graphics card with Vulkan", 6000)
        elif self.view.shading not in SHOW_PAINT:
            self.win.set_shading("lit")

    # -- reading -------------------------------------------------------------------------------------------------
    def refresh(self) -> None:
        if self.active:
            n = self.shown()
            if n is not None and n != self.node:  # what was clicked on the other object is not on this one
                self.path, self.source, self.last = [], None, None
                self.node = n
            try:
                r: dict = self.engine.paint_layers(self.node) if self.node else {"node": None, "layers": []}
                self.host, self.items = r["node"], r["layers"]
            except Exception:  # noqa: BLE001 - a node that does not paint now: the box says so
                self.host, self.items = None, []
            self.rows = flat_rows(self.items)
            self._follow_layer()
            self.detail = 0
            self.show, self.show_layer, self.data_layers = "picture", "", False
            if self.host:
                n_ = self.engine.scene.graph["nodes"][self.host]
                self.detail = int(n_["params"].get("detail", 0) or 0)
                self.show, self.show_layer = n_["params"].get("show", "picture"), n_["params"].get("show_layer", "")
                self.data_layers = n_.get("version", 1) < 2 and bool(self.items)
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
        if self.tool == "fill":
            return f"Fill · {FILL_BY[self.fill_by].lower()} · click on the surface"
        if self.tool == "path":
            n = len(self.path)
            return f"Path · {n} point{'' if n == 1 else 's'} · Enter ends it" if n else "Path · click points on the surface"
        if self.tool == "clone" and self.source is None:
            return "Clone · click what to copy from"
        what = TOOLS[self.tool] if self.tool in MOVERS else "Eraser" if self.tool == "erase" else f"{TIP_WORDS[self.tip]} brush"
        row = self.active_row()
        where = f" · {row['name']}" if row is not None else " · new layer"
        mirror = f" · mirror {self.mirror.upper()}" if self.mirror else ""
        return f"{what}{where}{mirror}"

    def active_row(self) -> dict | None:
        return next((r for r in self.rows if r["path"] == self.layer), None)

    def paint_layer(self) -> str | None:
        """The active layer when strokes can go into it (a paint layer), else None (a new one)."""
        row = self.active_row()
        return row["path"] if row is not None and row["kind"] == "paint" and not row["path_layer"] else None

    # -- settings ------------------------------------------------------------------------------------------------
    def set_tool(self, tool: str) -> None:
        if tool in TOOLS:
            if tool != self.tool:
                self.path = []
            self.tool = tool
            self.refresh()

    def toggle_channel(self, ch: str) -> None:
        if ch in CHANNEL_WORDS:
            self.channels ^= {ch}
            if ch == "metal" and ch in self.channels and self.metal <= 0.0:
                self.metal = 1.0  # lit to paint metal: at 0 the strokes would show nothing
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

    def cycle_fill(self) -> None:
        keys = list(FILL_BY)
        self.fill_by = keys[(keys.index(self.fill_by) + 1) % len(keys)]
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
            live = self.view.overlay_field  # what is on screen, also while finer paint is still cooking
            shown = live is not None and live.node == self.node
            st = store_of(live.field if shown else self.engine.field(self.host or self.node))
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
        if self.tool == "path" and not self.path:
            i = self.nearest(pos, self.path_points())
            if i is not None:
                self.drag = {"point": i, "to": None}
                return True
        p = self.surface(pos, self.node)
        if p is None:
            return False  # empty space: the view orbits as usual
        if self.tool == "path":
            self.path.append(p)
            self.refresh()
            return True
        if self.tool == "fill":
            self.fill_at(p)
            return True
        if self.tool == "clone" and self.source is None:
            self.set_source(p)
            return True
        self.stroke = {"points": [p], "pressures": [1.0], "screen": [QPointF(pos)], "radius": self.world_radius(p)}
        if self._shift and self.last is not None:
            self._line_from(self.last, pos)
        self.drag = {"stroke": True}
        self.wait_for_paint()
        return True

    def _line_from(self, start: np.ndarray, pos: QPointF) -> None:
        """Put a straight line (as seen) from ``start`` in front of the stroke's first point."""
        s = self.stroke
        xy, z = self.project(start[None])
        if s is None or z[0] <= 0:
            return
        a = QPointF(*xy[0])
        n = int(np.clip(math.hypot(pos.x() - a.x(), pos.y() - a.y()) / max(2.0, 0.5 * self.radius_px), 1, 200))
        pts, scr = [start], [a]
        for k in range(1, n):
            q = QPointF(a.x() + (pos.x() - a.x()) * k / n, a.y() + (pos.y() - a.y()) * k / n)
            p = self.surface(q, self.node)
            if p is not None:
                pts.append(p)
                scr.append(q)
        s["points"], s["screen"] = [*pts, *s["points"]], [*scr, *s["screen"]]
        s["pressures"] = [1.0] * len(s["points"])

    def set_source(self, p: np.ndarray) -> None:
        self.source = np.asarray(p, np.float64)
        self.win.notice("Clone copies from there: now paint  (C sets it again)", 4000)
        self.refresh()

    def path_points(self) -> np.ndarray:
        """The active path layer's points where they are now, or none."""
        row = self.active_row()
        if row is None or not row["path_layer"]:
            return np.zeros((0, 3))
        items = self.items
        ly: dict = {}
        for k in row["path"].split("."):
            ly = items[int(k)]
            items = ly.get("layers") or []
        st = (ly.get("strokes") or [{}])[0]
        pts = np.asarray((st.get("path") or {}).get("points") or [], np.float64).reshape(-1, 3)
        if not len(pts) or ly.get("frames"):  # on a body they are kept in its rest pose: not dragged here
            return np.zeros((0, 3))
        from ..paint.anchors import follow

        base = self.shape_node(self.node)
        f = self.engine.field(base) if base else None
        if f is None or not st.get("anchor"):
            return pts
        try:
            d = np.concatenate([pts, np.ones((len(pts), 3))], 1)
            return np.asarray(follow(f, st["anchor"], d))[:, :3]
        except Exception:  # noqa: BLE001 - the shape it follows is gone
            return pts

    def lays_down(self) -> tuple[list | None, dict]:
        """(colour, channels) the Path and Fill tools lay down: what is lit in the box."""
        from splatchar.paint.colors import srgb_to_acescg

        ch: dict = {k: round(float(getattr(self, k)), 3) for k in ("roughness", "metal", "height") if k in self.channels}
        if "emission" in self.channels:
            ch["emission"] = [round(float(v) * self.glow, 4) for v in srgb_to_acescg(np.array([self.color]))[0]]
        return ([round(v, 4) for v in self.color] if "color" in self.channels else None), ch

    def _lit(self) -> bool:
        if not self.channels:
            self.win.notice("Light a channel to paint in the Paint box (Colour, Rough, Metal, Height, Glow)", 5000)
        return bool(self.channels)

    def _radial(self) -> dict | None:
        n = int(round(self.copies))
        return {"count": n, "axis": "z"} if n > 1 else None

    def fill_at(self, p: np.ndarray) -> None:
        if self._lit():
            color, ch = self.lays_down()
            self.send("paint_fill_region", point=[round(float(v), 6) for v in p], by=self.fill_by, color=color, channels=ch)
            self.win.notice("Filling: it comes as a new layer on top", 3000)  # at once: the picture can take a while

    def end_path(self) -> None:
        pts, self.path = self.path, []
        if len(pts) >= 2 and self._lit():
            color, ch = self.lays_down()
            args: dict = {"points": [[round(float(v), 6) for v in q] for q in pts], "color": color, "channels": ch,
                          "radius": round(self.world_radius(pts[0]), 6), "hardness": round(self.hardness, 3),
                          "flow": round(self.flow, 3), "tip": self.tip, "mirror": self.mirror}  # fmt: skip
            if self._radial():
                args["radial"] = self._radial()
            self._sent.append(self.shape_node(self.node))
            self.send("paint_path", **args)
        self.refresh()

    def move(self, pos: QPointF) -> bool:
        if self.drag is not None and "point" in self.drag:
            p = self.surface(pos, self.node)
            if p is not None:
                self.drag["to"] = p
            return True
        s = self.stroke
        if s is None:
            return False
        last = s["screen"][-1]
        if self.steady >= 1.0:  # the brush is on a string behind the cursor
            far = math.hypot(pos.x() - last.x(), pos.y() - last.y())
            if far <= self.steady:
                return True
            k = 1.0 - self.steady / far
            pos = QPointF(last.x() + (pos.x() - last.x()) * k, last.y() + (pos.y() - last.y()) * k)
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
        if self.drag is not None and "point" in self.drag:
            d, self.drag = self.drag, None
            pts = [[round(float(v), 6) for v in q] for q in self.path_points()]
            if d["to"] is not None and d["point"] < len(pts):
                pts[d["point"]] = [round(float(v), 6) for v in d["to"]]
                self.send("paint_set_path", layer=self.layer, changes={"points": pts})
            return True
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
        if self._radial() and self.tool != "erase":
            args["radial"] = self._radial()
        if self.tool in MOVERS:
            del args["tip"]
            args.update(brush=self.tool, strength=round(self.strength, 3))
            if self.paint_layer() is not None:
                args["layer"] = self.paint_layer()
            if self.tool == "clone" and self.source is not None:
                args["source"] = [round(float(v), 6) for v in self.source]
            return args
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
            self.stop_waiting()
            return
        if self.tool == "paint" and not self._lit():
            self.stop_waiting()
            return
        self.last = np.asarray(s["points"][-1], np.float64)
        args = self.stroke_args(s)
        self.drying.append({"points": np.asarray(s["points"], np.float64), "radius": float(s["radius"]), "over": None,
                            "colour": self._wet_colour()})
        self.wait_for_paint()
        command = "paint_erase" if self.tool == "erase" else "paint_stroke"
        if "layer" not in args and self._sent and self.node is not None:
            self._held.append((self.node, command, args))  # quick strokes one after another share the new layer
            return
        self._sent.append(self.shape_node(self.node))
        self.send(command, **args)

    def _send_held(self) -> None:
        """Send the strokes that waited, each to the object it was drawn on, whatever is shown by now."""
        held, self._held = self._held, []
        for node, command, args in held:
            shape = self.shape_node(node)
            layer = self._made.get(shape)
            if layer is None and shape in self._sent:  # the first stroke on it is making the layer now
                self._held.append((node, command, args))
                continue
            if layer is not None:
                args["layer"] = layer
            self._sent.append(shape)
            self.win.send_args(command, {"node": node, **args})
        if not self._held:
            self._made = {}

    def stop_waiting(self) -> None:
        """Rendered goes on with its picture, unless paint is still on its way."""
        if self.waiting and not self.drying and self.stroke is None:
            self.waiting = False
            self.view.rest_view(0.0)

    def wait_for_paint(self) -> bool:
        """Without a graphics card Rendered's frames take the processor the new paint needs: strokes took minutes to
        show (2026-12-25). Its still picture waits until the paint is in (``shown_now``)."""
        from .vk.film import software_device

        self.waiting = self.view.shading == "rendered" and software_device(getattr(self.view, "device", None))
        if self.waiting:
            self.view.rest_view(120.0)  # (at most)
        return self.waiting

    def _dried(self) -> None:
        """A stroke's command is back: its wet paint stays until the view shows another picture of the object."""
        d = next((d for d in self.drying if d["over"] is None), None)
        if d is not None:
            d["over"] = (self.view.overlay_field,)

    def shown_now(self) -> None:
        """The view got a new picture of the object."""
        if self.drying:
            now = self.view.overlay_field
            self.drying = [d for d in self.drying if d["over"] is None or d["over"][0] is now]
            if self.overlay is not None:
                self.overlay.update()
        self.stop_waiting()

    # -- commands back ------------------------------------------------------------------------------------------
    def on_done(self, name: str, result) -> None:
        if name in ("paint_stroke", "paint_erase", "paint_path") and self._sent:
            shape = self._sent.pop(0)
            if name != "paint_path":
                self._dried()
            if isinstance(result, dict) and result.get("index") is not None:
                if self._held:
                    self._made[shape] = str(result["index"])
                if shape == self.shape_node(self.node):
                    self.layer = str(result["index"])
                    self._key = None
        if not self.active:
            self._send_held()
            return
        if name == "paint_set_layer":  # its content changed in place: the path still says which layer it is
            self._key = None
        if name in PAINT_COMMANDS and name not in PAINT_READS or name in OTHER_EDITS:
            if self.shown() is None:
                self.win.edit_mode.set_mode("object")
                return
            self.refresh()
        if self._held and not self._sent:
            self._send_held()

    def on_failed(self, message: str) -> None:
        head = message.split(":", 1)[0]
        if head in ("paint_stroke", "paint_erase", "paint_path") and self._sent:
            self._sent.pop(0)
            self.drying = [d for d in self.drying if d is not next((q for q in self.drying if q["over"] is None), None)]
            self.shown_now()
            self._send_held()
        if self.active and head in PAINT_COMMANDS:
            self.win.notice(message.split(":", 1)[-1].strip(), 6000)

    # -- keys ----------------------------------------------------------------------------------------------------
    def key(self, k, shift: bool) -> None:  # noqa: ARG002
        if k == Qt.Key.Key_Escape:
            if self.adjust is not None:
                self.radius_px = self.adjust["start"]
                self.adjust = None
            self.stroke = self.drag = None
            self.stop_waiting()
            if self.path:  # the first Escape drops the points, the next the tool
                self.path = []
            elif self.tool != "paint":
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
        elif k == Qt.Key.Key_S:
            self.set_tool("paint" if self.tool == "smudge" else "smudge")
        elif k == Qt.Key.Key_C:
            p = self.surface(self.hover, self.node) if self.hover is not None else None
            self.tool = "clone"
            self.source = None
            if p is not None:
                self.set_source(p)
            self.refresh()
        elif k in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.end_path()
        elif k == Qt.Key.Key_Backspace:
            self.path = self.path[:-1]
            self.refresh()
        elif k == Qt.Key.Key_N:
            self.pick_layer(None)
            self.win.notice("The next stroke starts a new paint layer", 2500)

    def eventFilter(self, obj, e) -> bool:
        from PySide6.QtCore import QEvent

        if obj is self.view and self.active and e.type() == QEvent.Type.MouseButtonPress:
            self._shift = bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if obj is self.view and self.active and e.type() == QEvent.Type.MouseButtonDblClick and self.tool == "path":
            self.end_path()  # its first click added the last point
            return True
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
        if self.tool == "erase" or self.tool in MOVERS:
            return col("text.hi", alpha)
        c = QColor.fromRgbF(*self.color)
        c.setAlphaF(alpha)
        return c

    def _wet_colour(self) -> QColor:
        return self.brush_colour(0.55 * self.flow if self.tool == "paint" else 0.25)

    @staticmethod
    def _wet(p: QPainter, pts: list, colour: QColor, radius: float) -> None:
        pen = QPen(colour, 2 * radius)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        if len(pts) == 1:
            p.drawPoint(pts[0])
        for a, b in zip(pts[:-1], pts[1:], strict=True):
            p.drawLine(a, b)

    def paint(self, p: QPainter, w: int, h: int) -> None:
        super().paint(p, w, h)
        s = self.stroke
        for d in self.drying:
            xy, z = self.project(d["points"])
            if (z > 0).all():
                r_px = d["radius"] * self._scale() / max(float(z.mean()), 1e-6)
                self._wet(p, [QPointF(float(x), float(y)) for x, y in xy], d["colour"], r_px)
        if s is not None and len(s["screen"]) > 0:  # the wet paint along the path, at the brush's width
            self._wet(p, s["screen"], self._wet_colour(), self.radius_px)
        self._paint_points(p)
        at = self.adjust["press"] if self.adjust is not None else self.hover
        if at is None:
            return
        if self.tool in ("pick", "fill") or (self.tool == "clone" and self.source is None):
            word = {"pick": "Pick colour", "fill": f"Fill: {FILL_BY[self.fill_by].lower()}"}.get(self.tool, "Copy from here")
            self.label(p, word, at + QPointF(12, 12))
            return
        if s is not None and self.steady >= 1.0:  # the string to the brush
            p.setPen(QPen(col("text.hi", 0.6), 1.0, Qt.PenStyle.DashLine))
            p.drawLine(s["screen"][-1], at)
            at = s["screen"][-1]
        r = self.radius_px
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(col("edit.keyline", 0.67), 3))
        p.drawEllipse(at, r, r)
        p.setPen(QPen(self.brush_colour(0.95), 1.6))
        p.drawEllipse(at, r, r)
        p.setPen(QPen(col("text.hi", 0.5), 1.0, Qt.PenStyle.DashLine))
        p.drawEllipse(at, r * self.hardness, r * self.hardness)  # the hardness cue: the inner ring
        word = TIP_WORDS[self.tip] if self.tool == "paint" else TOOLS[self.tool]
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

    def _paint_points(self, p: QPainter) -> None:
        """The path being clicked, or the active path's points; and the clone brush's source."""
        if self.tool == "path":
            pts = np.array(self.path).reshape(-1, 3) if self.path else self.path_points()
            picked = -1
            if self.drag is not None and "point" in self.drag:
                picked = self.drag["point"]
                if self.drag["to"] is not None and picked < len(pts):
                    pts = pts.copy()
                    pts[picked] = self.drag["to"]
            xy, z = self.project(pts)
            self.lines(p, xy, z, False, "text.hi", 0.8)
            if self.path and self.hover is not None and z[-1] > 0:
                p.setPen(QPen(col("text.hi", 0.6), 1.0, Qt.PenStyle.DashLine))
                p.drawLine(QPointF(*xy[-1]), self.hover)
            for i, (c, zz) in enumerate(zip(xy, z, strict=True)):
                if zz > 0:
                    self.dot(p, QPointF(*c), i == picked)
        elif self.tool == "clone" and self.source is not None:
            xy, z = self.project(self.source[None])
            if z[0] > 0:
                c = QPointF(*xy[0])
                self.dot(p, c, True)
                self.label(p, "Copies from", c + QPointF(8, 8))

    def describe(self) -> dict:
        return {"active": self.active, "node": self.node, "host": self.host, "tool": self.tool, "tip": self.tip,
                "color": self.color, "channels": sorted(self.channels), "radius_px": self.radius_px,
                "flow": self.flow, "hardness": self.hardness, "mirror": self.mirror, "layer": self.layer,
                "rows": self.rows, "detail": self.detail, "path": len(self.path), "show": self.show,
                "fill_by": self.fill_by, "steady": self.steady, "copies": self.copies, "strength": self.strength}  # fmt: skip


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

