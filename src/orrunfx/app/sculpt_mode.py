# SPDX-License-Identifier: GPL-3.0-or-later
"""Sculpt mode in the viewport (M3, docs/SCULPT_MODE.md).

Pick Sculpt in the mode row (or the Ctrl+Tab pie) with a field shown. Drag on the surface to stroke: Ctrl inverts,
Shift smooths while held, the pen's pressure scales strength. F sets the radius and Shift+F the strength (move the
mouse, click to keep), Shift+Space opens the brush pie, M picks the mask brush, X turns the mirror on and off. On a
Character Body, 1 to 5 pick the tissue the next layer lands on (Bone, Muscle, Fat, Skin, Detail) and the body's
joints show as handles: drag one along its bone to change the bone's length; the layers follow. Every stroke is one
``sculpt_stroke`` command (one undo step) into the active Sculpt Layer, or into a new one when the tissue changes.

The brush ring, the stroke's path, the mirror plane and the tissue word are drawn on a see-through layer over the
view; the shape itself is the field the viewport already draws.
"""

from __future__ import annotations

import json
import math

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

from ..sculpt.brushes import BRUSH_WORDS, BRUSHES, FALLOFFS, STAMPS, WHOLE_STROKE
from ..sculpt.commands import SCULPT_COMMANDS, SCULPT_READS, dab_positions, jitter, stabilize
from .theme import TOKENS

TISSUE_KEYS = {Qt.Key.Key_1: "bone", Qt.Key.Key_2: "muscle", Qt.Key.Key_3: "fat", Qt.Key.Key_4: "skin",
               Qt.Key.Key_5: "detail"}  # fmt: skip
TISSUE_WORDS = {"surface": "Surface", "bone": "Bone", "muscle": "Muscle", "fat": "Fat", "skin": "Skin",
                "detail": "Detail"}  # fmt: skip
PIE_BRUSHES = ("draw", "clay_strips", "inflate", "smooth", "grab", "crease", "flatten", "mask")
OTHER_EDITS = ("undo", "redo", "set_node_param", "set_node_flag", "delete_node", "connect", "disconnect",
               "load_scene", "new_scene")  # commands that can change the stack Sculpt mode works on
SPACING = 0.1  # dabs every tenth of the radius
PREVIEW_MS = 90  # live stroke preview: at most this often
# gesture tools: drag a box, a lasso or a line on the view (docs/SCULPT_MODE.md "Masks, face sets and gestures")
GESTURES = {"mask_box": ("box", "Box Mask"), "mask_lasso": ("lasso", "Lasso Mask"), "hide_box": ("box", "Box Hide"),
            "trim_box": ("box", "Box Trim"), "trim_lasso": ("lasso", "Lasso Trim"),
            "line_project": ("line", "Line Project")}  # fmt: skip
MARK_POINTS = 6000  # mask / face set dots the overlay draws
MASK_FILTERS = ("grow", "shrink", "smooth", "sharpen", "contrast", "invert", "clear")
SCULPT_NOTE = "Sculpt · drag on the surface · Ctrl inverts, Shift smooths · F radius, Shift+F strength · Tab: Object"


def col(key: str, alpha: float | None = None) -> QColor:
    from .stage.glass import colour

    c = QColor(colour(str(TOKENS[key])))
    if alpha is not None:
        c.setAlphaF(alpha)
    return c


def hit(f, o: np.ndarray, d: np.ndarray, steps: int = 160) -> np.ndarray | None:
    """Where a ray first meets a field's surface (sphere tracing), or None."""
    lo, hi = (np.asarray(b, np.float64) for b in f.bounds())
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / np.where(np.abs(d) < 1e-12, 1e-12, d)
        t0 = np.max(np.minimum((lo - o) * inv, (hi - o) * inv))
        t1 = np.min(np.maximum((lo - o) * inv, (hi - o) * inv))
    if not np.isfinite(t0) or t1 < max(t0, 0.0):
        return None
    t = max(t0, 0.0)
    eps = 1e-5 * max(float(np.max(hi - lo)), 1e-3)
    cap = 0.01 * max(float(np.linalg.norm(hi - lo)), 1e-3)  # thin sculpted parts are not stepped over
    prev = t
    # step by the distance itself (a sculpted field is close to a true distance away from fresh strokes, while its
    # Lipschitz bound is set by the steepest brush), and bisect when a step lands inside
    for _ in range(steps):
        p = o + t * d
        s = float(f.distance(p[None])[0])
        if abs(s) < eps:
            return p
        if s < 0:
            a, b = prev, t
            for _ in range(30):
                m = 0.5 * (a + b)
                if float(f.distance((o + m * d)[None])[0]) > 0:
                    a = m
                else:
                    b = m
            return o + b * d
        prev = t
        t += min(max(s, eps), cap)
        if t > t1:
            return None
    return None


class SculptOverlay(QWidget):
    def __init__(self, viewport: QWidget, mode: SculptMode):
        super().__init__(viewport)
        self.setObjectName("sculptOverlay")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.mode = mode
        self.hide()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.mode.view.paint_views(p, lambda: self.mode.paint(p, self.width(), self.height()))
        p.end()


class SculptMode(QObject):
    """Sculpt mode's state, keys and strokes; MainWindow owns one (``win.sculpt_mode``)."""

    changed = Signal()

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.active = False
        self.brush = "clay_strips"
        self.radius_px = 60.0
        self.strength = 0.5
        self.falloff = "smooth"
        self.stamp = "none"
        self.symmetry = "x"
        self.radial = 1  # copies of each stroke turned round the radial axis (1: off)
        self.radial_axis = "z"
        self.onto: list[str] = []  # the nodes the Project brush goes to
        self.health: dict | None = None  # the active layer's field health (sculpt_health), None: not read yet
        self.spacing = SPACING  # dab spacing, in radii
        self.stabilize = 0.0  # lazy-mouse rope, in radii (0 = off)
        self.jitter = 0.0  # dabs moved across the stroke by up to this many radii
        self.marks: dict | None = None  # load_marks: the active layer's mask and face set dots
        self.tile_count = 1  # tiling symmetry: copies along tile_offset
        self.tile_offset = (0.0, 0.0, 0.0)
        self.angle = 60.0  # multiplane scrape
        self.tool: str | None = None  # a gesture tool instead of the brush (GESTURES), or None
        self.gesture: list[QPointF] | None = None  # the gesture being drawn, in view pixels
        self.tissue = "surface"
        self._hover_queued = False
        self._own_strokes = 0  # sculpt_stroke commands this mode sent that have not come back
        self.driver = ""  # the driver joint a new layer gets (set on the panel before its first stroke)
        self.layer: str | None = None  # the active Sculpt Layer node (None: a new one on the next stroke)
        self.base: str | None = None  # the field under the layer stack
        self.info: dict = {}  # sculpt_body
        self.layers: list[dict] = []  # sculpt_layers rows
        self.hover: QPointF | None = None
        self.hover_world: np.ndarray | None = None
        self.stroke: dict | None = None  # {points, pressures, screen, brush, invert, plane}
        self.adjust: dict | None = None  # F / Shift+F: {what, press, start}
        self.joint_drag: dict | None = None
        self.pie = None
        self.overlay: SculptOverlay | None = None
        self._note_before: str | None = None
        self._preview_wanted = False  # the stroke moved since the last live preview
        self._preview_timer_on = False
        self._preview_gen = None  # the layer's generation the last preview showed (for dirty lists)

    # -- hooking in ----------------------------------------------------------------------------------------
    @property
    def view(self):
        return self.win.viewport

    @property
    def engine(self):
        return self.win.engine

    def attach(self) -> None:
        self.overlay = SculptOverlay(self.view, self)
        self.view.installEventFilter(self)
        prev = self.view.on_painted

        def painted(prev=prev):
            if prev is not None:
                prev()
            if self.active and self.overlay is not None:
                self.overlay.setGeometry(self.view.rect())
                self.overlay.update()

        self.view.on_painted = painted

    def node(self) -> str | None:
        g = self.engine.scene.graph
        n = g.get("display")
        return n if n in g.get("nodes", {}) else None

    def field(self):
        n = self.node()
        return self.engine.field(n) if n else None

    # -- entering and leaving --------------------------------------------------------------------------------
    def enter(self) -> bool:
        from ..core import native

        if not native.has("SculptStroke"):  # brushes run in the compiled core only (docs/NATIVE_CORE.md)
            self.win.notice("Sculpt mode needs Orrun FX's compiled core, which this install does not have; "
                            "reinstall, or build it (docs/NATIVE_CORE.md)", 8000)  # fmt: skip
            return False
        n = self.node()
        if n is None or self.engine.field(n) is None:
            self.win.notice("Sculpt mode works on a field: show a field node or a Character Body first", 6000)
            return False
        self.active = True
        self.layer = n if self.engine.scene.graph["nodes"][n]["type"] == "sculpt_layer" else None
        self.refresh()
        self.load_marks()
        if self.info.get("body") and self.tissue == "surface":
            self.tissue = "muscle"
        if self.overlay is not None:
            self.overlay.setGeometry(self.view.rect())
            self.overlay.show()
            self.overlay.raise_()
        self.view.setFocus()
        self.view.setMouseTracking(True)
        self._note(True)
        self.win.notice(SCULPT_NOTE, 5000)
        return True

    def leave(self) -> None:
        self.active = False
        self.stroke = self.adjust = self.joint_drag = None
        self.hover = None
        if self.overlay is not None:
            self.overlay.hide()
        self._note(False)
        box = getattr(self.win, "sculpt_panel", None)
        if box is not None:
            box.hide()

    def _note(self, on: bool) -> None:
        self.win._refresh_handles()  # they step aside for the brush
        st = getattr(self.win, "stage", None)
        if st is None:
            return
        if on and self._note_before is None:
            self._note_before = st._note
            st.set_note(SCULPT_NOTE)
        elif not on and self._note_before is not None:
            now = getattr(self.win, "stage_note", None)  # as it is now: the scene may have changed since entering
            st.set_note(now() if now is not None else self._note_before)
            self._note_before = None

    # -- reading ------------------------------------------------------------------------------------------------
    def refresh(self) -> None:
        n = self.node()
        if not self.active or n is None:
            return
        try:
            stack = self.engine.sculpt_layers(n)
            self.layers, self.base = stack["layers"], stack["base"]
            self.info = self.engine.sculpt_body(self.base) if self.base else {}
        except Exception:  # noqa: BLE001 - a node that does not cook now: the box says what it can
            self.layers, self.info = [], {}
        names = {r["name"] for r in self.layers}
        if self.layer is not None and self.layer not in names:  # None: the next stroke starts a new layer
            self.layer = self.layers[-1]["name"] if self.layers else None
        row = self.active_row()
        if row is not None and row["tissue"] != "surface" and self.info.get("body"):
            self.tissue = row["tissue"]  # a layer keeps its tissue: what the box says is where strokes land
        st = getattr(self.win, "stage", None)
        if st is not None:
            st.set_mode("sculpt", f"Sculpt · {self.summary()}")
        box = getattr(self.win, "sculpt_panel", None)
        if box is not None:
            box.sync()
        if self.overlay is not None:
            self.overlay.update()
        self.changed.emit()

    def summary(self) -> str:
        t = TISSUE_WORDS.get(self.tissue, self.tissue)
        if self.tool is not None:
            return f"{GESTURES[self.tool][1]} · drag on the view"
        return f"{BRUSH_WORDS[self.brush]} on {t}" + (f" · {self.layer}" if self.layer else " · new layer")

    def active_row(self) -> dict | None:
        return next((r for r in self.layers if r["name"] == self.layer), None)

    # -- settings -------------------------------------------------------------------------------------------------
    def set_brush(self, b: str) -> None:
        if b in BRUSHES:
            self.brush = b
            self.refresh()

    def set_tissue(self, t: str) -> None:
        """The tissue the next stroke lands on: a layer owns its tissue, so another tissue starts a new layer."""
        if not self.info.get("body") and t != "surface":
            self.win.notice("Tissues are for a Character Body; a plain field sculpts its surface", 4000)
            return
        self.tissue = t
        row = self.active_row()
        if row is not None and row["tissue"] != t:
            match = next((r["name"] for r in reversed(self.layers) if r["tissue"] == t), None)
            self.layer = match
        self.refresh()

    def cycle(self, what: str) -> None:
        if what == "falloff":
            opts = [f for f in FALLOFFS if f != "curve"]
            self.falloff = opts[(opts.index(self.falloff) + 1) % len(opts)] if self.falloff in opts else opts[0]
        elif what == "stamp":
            self.stamp = STAMPS[(STAMPS.index(self.stamp) + 1) % len(STAMPS)]
        self.refresh()

    def toggle_symmetry(self, axis: str = "x") -> None:
        s = set(self.symmetry)
        s ^= {axis}
        self.symmetry = "".join(a for a in "xyz" if a in s)
        self.win.notice(f"Mirror {', '.join(self.symmetry.upper()) or 'off'}", 2500)
        self.refresh()

    def new_layer(self) -> None:
        self.layer = None
        self.driver = ""
        self.win.notice("The next stroke starts a new layer", 2500)
        self.refresh()

    def show_pie(self) -> None:
        from .edit_mode import PieMenu

        if self.pie is not None:
            self.pie.deleteLater()
        self.pie = PieMenu(self.view, "Brush", [(b, BRUSH_WORDS[b]) for b in PIE_BRUSHES], self.brush)
        self.pie.chosen.connect(self.set_brush)
        pos = self.hover or self.view.view_middle()
        self.pie.popup(pos)

    # -- the view -------------------------------------------------------------------------------------------------
    def _scale(self) -> float:
        v = self.view
        return 0.5 * v.view_height() / math.tan(0.5 * v.camera.fov)

    def _world_radius(self, at: np.ndarray) -> float:
        z = float((np.asarray(at) - self.view.camera.eye()) @ self.view.camera.basis()[0])
        return max(self.radius_px * max(z, 1e-4) / self._scale(), 1e-5)

    def _hit(self, pos: QPointF) -> np.ndarray | None:
        f = self.field()
        if f is None:
            return None
        o, d = self.view._ray(pos)
        try:
            return hit(f, np.asarray(o, float), np.asarray(d, float))
        except Exception:  # noqa: BLE001 - a field mid-edit
            return None

    def _on_plane(self, pos: QPointF, through: np.ndarray) -> np.ndarray:
        o, d = (np.asarray(v, float) for v in self.view._ray(pos))
        n = self.view.camera.basis()[0]
        t = float((through - o) @ n) / max(float(d @ n), 1e-9)
        return o + t * d

    def _project(self, pts):
        v = self.view
        return v.project(pts)

    # -- strokes --------------------------------------------------------------------------------------------------
    def begin(self, pos: QPointF, mods, pressure: float = 1.0) -> bool:
        p = self._hit(pos)
        if p is None:
            return False
        brush = self.brush
        self._preview_gen = None
        if mods & Qt.KeyboardModifier.ShiftModifier and brush != "mask":
            brush = "smooth"
        if brush == "project" and not self.targets():
            self.win.notice("The Project brush needs another field to go to: pick one under Project Onto in the "
                            "Sculpt box", 6000)  # fmt: skip
            return False
        self.stroke = {"points": [p], "pressures": [pressure], "screen": [pos], "brush": brush,
                       "invert": bool(mods & Qt.KeyboardModifier.ControlModifier), "start": p,
                       "radius": self._world_radius(p)}  # fmt: skip
        return True

    def extend(self, pos: QPointF, pressure: float = 1.0) -> None:
        s = self.stroke
        if s is None:
            return
        if s["brush"] in ("grab", "elastic_grab", "snake_hook", "rotate", "pose"):
            p = self._on_plane(pos, s["points"][-1] if s["brush"] == "snake_hook" else s["start"])
        else:
            p = self._hit(pos)
            if p is None:
                return
        s["points"].append(p)
        s["pressures"].append(pressure)
        s["screen"].append(pos)
        self._want_preview()

    def finish(self) -> None:
        s, self.stroke = self.stroke, None
        self._preview_wanted = False
        if s is None:
            return
        args = self._stroke_args(s)
        self._own_strokes += 1
        self.health = None  # about the layer as it was
        self.win.send_args("sculpt_stroke", args)

    def _stroke_args(self, s: dict) -> dict:
        """sculpt_stroke's arguments for stroke ``s`` as drawn so far (the live preview uses the same ones, so
        its last cook is the cook the finished stroke makes)."""
        pts = np.array(s["points"])
        r = s["radius"]
        if s["brush"] in WHOLE_STROKE:
            dabs = np.array([pts[0], pts[-1]])
            prs = np.array([s["pressures"][0], s["pressures"][-1]])
        else:
            if self.stabilize > 0 and len(pts) > 1:
                pts = stabilize(pts, self.stabilize * r)
                s = dict(s, pressures=list(np.interp(np.linspace(0, 1, len(pts)), np.linspace(0, 1, len(s["pressures"])),
                                                     s["pressures"])))
            dabs = dab_positions(pts, r, self.spacing) if len(pts) > 1 else pts
            if self.jitter > 0:
                dabs = jitter(dabs, r, self.jitter, seed=len(dabs))
            sp = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))] if len(pts) > 1 else np.zeros(1)
            sd = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(dabs, axis=0), axis=1))] if len(dabs) > 1 else np.zeros(1)
            prs = np.interp(sd, sp, np.asarray(s["pressures"])) if len(pts) > 1 else np.asarray(s["pressures"][:1])
        stroke = {"brush": s["brush"], "radius": round(r, 6), "strength": round(self.strength, 3),
                  "dabs": [[round(float(v), 6) for v in q] + [round(float(pr), 3)] for q, pr in zip(dabs, prs,
                                                                                                    strict=True)],
                  "falloff": self.falloff, "stamp": self.stamp, "symmetry": self.symmetry}  # fmt: skip
        if s["brush"] == "multiplane_scrape" and self.angle != 60.0:
            stroke["angle"] = round(float(self.angle), 2)
        if self.tile_count > 1 and any(self.tile_offset):
            stroke["tile_count"] = int(self.tile_count)
            stroke["tile_offset"] = [round(float(v), 6) for v in self.tile_offset]
        if s["invert"]:
            stroke["invert"] = True
        if self.radial > 1:
            stroke["radial"], stroke["radial_axis"] = int(self.radial), self.radial_axis
        if self.symmetry or self.radial > 1:
            stroke["origin"] = [round(float(v), 6) for v in self._centre()]
        args = {"node": self.node(), "stroke": stroke}
        if s["brush"] == "project" and self.onto:
            args["project_onto"] = [n for n in self.onto if n in self.engine.scene.graph["nodes"]]
        if self.layer:
            args["layer"] = self.layer
        else:
            args["tissue"] = self.tissue
            args["new_layer"] = True
            if self.driver and self.info.get("body"):
                args["driver"] = self.driver
        return args

    def _centre(self) -> np.ndarray:
        """What mirrored and radial strokes repeat about: the middle of the field, or a body's own origin."""
        if self.info.get("body"):
            return np.zeros(3)
        lo, hi = self._base_bounds()
        return (np.asarray(lo, float) + np.asarray(hi, float)) / 2

    def ghosts(self, at) -> np.ndarray:
        """Where the brush's copies land for a point under the cursor: every mirror and radial copy but its own."""
        from ..sculpt.brushes import Stroke, mirrors

        st = Stroke("draw", 1.0, symmetry=self.symmetry, radial=self.radial, radial_axis=self.radial_axis)
        o, p = self._centre(), np.asarray(at, float)
        return np.array([o + M @ (p - o) for M in mirrors(st)[1:]]).reshape(-1, 3)

    def set_radial(self, count: int, axis: str | None = None) -> None:
        self.radial = max(1, min(int(count), 64))
        if axis in ("x", "y", "z"):
            self.radial_axis = axis
        self.win.notice(f"Radial: {self.radial} copies round {self.radial_axis.upper()}" if self.radial > 1
                        else "Radial off", 2500)  # fmt: skip
        self.refresh()

    # -- the Project brush's targets ---------------------------------------------------------------------------
    def onto_choices(self) -> list[str]:
        """The nodes the Project brush could go to: every field in the graph that this one does not feed or read."""
        from ..core.nodegraph import type_for

        g, here = self.engine.scene.graph, self.node()
        links = [lk for lk in g.get("links", []) if lk["in"] != "project onto"]

        def reach(a: str, b: str) -> set:
            seen, todo = {here}, [here]
            while todo:
                n = todo.pop()
                for lk in links:
                    if lk[a] == n and lk[b] not in seen:
                        seen.add(lk[b])
                        todo.append(lk[b])
            return seen

        ours = reach("to", "from") | reach("from", "to")
        out = []
        for n in g["nodes"]:
            if n in ours:
                continue
            try:
                if any(s.type == "field" for s in type_for(g["nodes"][n]).outputs):
                    out.append(n)
            except Exception:  # noqa: BLE001 - a node of a type this install does not know
                continue
        return out

    def targets(self) -> list[str]:
        """What a Project stroke goes to now: the picked nodes and those already wired into the layer."""
        g = self.engine.scene.graph
        wired = [lk["from"] for lk in g.get("links", []) if lk["to"] == self.layer and lk["in"] == "project onto"]
        return list(dict.fromkeys([*wired, *(n for n in self.onto if n in g["nodes"])]))

    def set_onto(self, node: str) -> None:
        """Turn a Project target on or off. One this layer's strokes already went to stays: they still follow it."""
        links = self.engine.scene.graph.get("links", [])
        if any(lk["from"] == node and lk["to"] == self.layer and lk["in"] == "project onto" for lk in links):
            self.win.notice(f"This layer's strokes already follow {node}: start a New Layer (N) to project onto "
                            "something else only", 5000)  # fmt: skip
            self.refresh()
            return
        self.onto = [n for n in self.onto if n != node] if node in self.onto else [*self.onto, node]
        self.refresh()

    # -- field health ----------------------------------------------------------------------------------------
    def check_health(self) -> None:
        """Read the active layer's field health for the box."""
        if not self.layer:
            self.win.notice("Sculpt a stroke first: health is about a layer's strokes", 4000)
            return
        try:
            self.health = {**self.engine.sculpt_health(self.layer, 4000), "layer": self.layer}
        except Exception as e:  # noqa: BLE001 - a layer mid-edit: say why
            self.win.notice(f"Could not check the field: {e}", 5000)
            self.health = None
        self.refresh()

    def health_word(self) -> str:
        h = self.health
        if not h or h.get("layer") != self.layer:
            return "Check Health"
        if h["old_strokes"]:
            return f"Re-measure {h['old_strokes']} Old Strokes"
        return f"Health: {'Good' if h['healthy'] else 'Stretched'} ({h['within'] * 100:.0f}%)"

    def health_click(self) -> None:
        h = self.health
        if h and h.get("layer") == self.layer and h["old_strokes"]:
            self.health = None
            self.win.send_args("sculpt_remeasure", {"layer": self.layer})
        else:
            self.check_health()

    # -- gestures, masks and parts ----------------------------------------------------------------------------
    def load_marks(self) -> None:
        """The active layer's mask and face sets as surface points with normals, for the overlay to draw (masked
        areas darkened, face sets tinted); none when the layer has neither."""
        self.marks = None
        if not self.active or not self.layer:
            return
        try:
            m = self.engine.sculpt_marks(self.layer, MARK_POINTS)
        except Exception:  # noqa: BLE001 - a layer mid-edit: nothing to draw
            return
        P = np.asarray(m["points"], float).reshape(-1, 3)
        mask, sets = np.asarray(m["mask"], float), np.asarray(m["set"], int)
        keep = (mask > 0.05) | (sets > 0)
        if not keep.any():
            return
        P, mask, sets = P[keep], mask[keep], sets[keep]
        f = self.engine.field(self.layer)
        try:
            n = np.asarray(f.gradient(P), float) if f is not None else np.zeros_like(P)
        except Exception:  # noqa: BLE001
            n = np.zeros_like(P)
        self.marks = {"points": P, "normals": n, "mask": mask, "set": sets}

    def _paint_marks(self, p: QPainter) -> None:
        mk = self.marks
        if not mk:
            return
        xy, z = self._project(mk["points"])
        eye = np.asarray(self.view.camera.eye(), float)
        facing = ((eye - mk["points"]) * mk["normals"]).sum(axis=1) > 0
        show = (z > 0) & facing
        p.setPen(Qt.PenStyle.NoPen)
        for i in np.nonzero(show)[0]:
            s = int(mk["set"][i])
            if s > 0:  # a face set: one of the edit tints, by id
                b = col("edit.select")
                c = QColor.fromHsvF((b.hueF() + s * 0.61803) % 1.0, 0.6 * b.saturationF(), b.valueF(), 0.55)
                p.setBrush(c)
                p.drawEllipse(QPointF(xy[i, 0], xy[i, 1]), 2.2, 2.2)
            if mk["mask"][i] > 0.05:  # masked: darkened, as in every sculpt tool
                p.setBrush(col("edit.keyline", 0.85 * float(mk["mask"][i])))
                p.drawEllipse(QPointF(xy[i, 0], xy[i, 1]), 2.6, 2.6)

    def set_tool(self, tool: str | None) -> None:
        """Pick a gesture tool (GESTURES) or None for the brush again."""
        if tool is not None and tool not in GESTURES:
            raise ValueError(f"unknown gesture tool {tool!r}")
        self.tool = tool
        self.gesture = None
        self.refresh()

    def gesture_word(self) -> str:
        return GESTURES[self.tool][1] if self.tool else "Brush"

    def view_matrix(self) -> list:
        """The view's world-to-clip matrix (rows first) matching camera.project: NDC x right, y up."""
        v = self.view
        _x, _y, w, h = v.view_rect()
        f, r, u = (np.asarray(a, float) for a in v.camera.basis())
        eye = np.asarray(v.camera.eye(), float)
        if v.camera.ortho:
            k, deep = v.camera.wide(h), v.camera.DEEP * v.camera.distance
            M = np.zeros((4, 4))
            M[0, :3], M[1, :3], M[2, :3], M[3, 3] = (2 * k / w) * r, (2 * k / h) * u, f / deep, 1.0
            M[:3, 3] = -M[:3, :3] @ np.asarray(v.camera.target, float)
            return [round(float(x), 9) for x in M.ravel()]
        s = 0.5 * h / math.tan(0.5 * v.camera.fov)
        near, far = 1e-3, 1e4  # GL-style depth (z = -1 at near, +1 at far) so the matrix inverts
        a, b = (far + near) / (far - near), -2 * far * near / (far - near)
        M = np.zeros((4, 4))
        M[0, :3], M[1, :3], M[2, :3], M[3, :3] = (2 * s / w) * r, (2 * s / h) * u, a * f, f
        M[:, 3] = -M[:, :3] @ eye
        M[2, 3] += b
        return [round(float(x), 9) for x in M.ravel()]

    def ndc(self, pts) -> list:
        v = self.view
        x, y, w, h = v.view_rect()
        return [[round((p.x() - x - w / 2) / (w / 2), 6), round((h / 2 - p.y() + y) / (h / 2), 6)] for p in pts]

    def send_gesture(self, pts: list) -> None:
        """Send the drawn gesture: a mask / hide op on the layer, or a trim of the shown field."""
        tool = self.tool
        if tool is None or len(pts) < 2:
            return
        shape = GESTURES[tool][0]
        if shape == "box":
            a, b = pts[0], pts[-1]
            pts = [a, QPointF(b.x(), a.y()), b, QPointF(a.x(), b.y())]
        elif shape == "line":
            pts = [pts[0], pts[-1]]
        if shape != "line" and len(pts) < 3:
            return
        ndc, mat = self.ndc(pts), self.view_matrix()
        node = self.node()
        if tool.startswith("trim") or tool == "line_project":
            self.win.send_args("sculpt_trim", {"node": node, "shape": "lasso" if shape == "box" else shape,
                                               "points": ndc, "matrix": mat, "mode": "cut"})  # fmt: skip
            return
        op = {"op": "gesture", "shape": "lasso" if shape == "box" else shape, "points": ndc, "matrix": mat,
              "target": "hide" if tool == "hide_box" else "mask"}  # fmt: skip
        self.send_op(op)

    def send_op(self, op: dict) -> None:
        args = {"node": self.node(), "op": op}
        if self.layer:
            args["layer"] = self.layer
        else:
            args["new_layer"] = True
        self.win.send_args("sculpt_op", args)

    def mask_filter(self, mode: str) -> None:
        if mode not in MASK_FILTERS:
            raise ValueError(mode)
        self.send_op({"op": "mask_filter", "mode": mode, "amount": 1})

    def mask_from(self, source: str) -> None:
        op = {"op": "mask_from", "source": source, "combine": "replace"}
        if source == "slope":
            f, _r, _u = self.view.camera.basis()
            op.update(direction=[-float(v) for v in f], angle=45.0)  # faces turned toward the view
        self.send_op(op)

    def show_all(self) -> None:
        self.send_op({"op": "show", "sets": []})

    def extract(self, mode: str = "extract") -> None:
        if not self.layer:
            self.win.notice("Extract works on a Sculpt Layer's mask: paint a mask first (M)", 5000)
            return
        self.win.send_args("sculpt_extract", {"node": self.layer, "mode": mode})

    # -- live preview ----------------------------------------------------------------------------------------
    def _want_preview(self) -> None:
        """Show the stroke as it is drawn, at most every PREVIEW_MS: the layer's bricks are re-cooked off the UI
        thread with the stroke so far (only this stroke replays) and the view takes the field's quick bricks. A
        view that uploads bricks itself (``sculpt_bricks(layer, generation, dirty)``, the Slang viewport) also
        gets the layer's generation and the bricks that changed since the last preview."""
        if self.stroke is None or self.stroke["brush"] == "mask":
            return
        self._preview_wanted = True
        if self._preview_timer_on:
            return
        self._preview_timer_on = True
        QTimer.singleShot(PREVIEW_MS, self, self._preview)

    def _preview(self) -> None:
        self._preview_timer_on = False
        if not self._preview_wanted or self.stroke is None:
            return
        self._preview_wanted = False
        win, engine = self.win, self.engine
        args = self._stroke_args(self.stroke)
        frame = float(win.slider.value())
        field_view = win._field_view_args()
        sink = getattr(self.view, "sculpt_bricks", None)
        before = self._preview_gen
        drawn = self.stroke  # a result that comes back after this stroke ended is dropped

        def work():  # on the geometry thread
            try:
                data, shown, plan = engine._sculpt_preview(**args)
            except Exception as e:  # noqa: BLE001 - a stroke that cannot preview still finishes as a command
                return None, str(e), None, None, None
            live, err, _is = win._live_field_of(engine, shown, frame, data, field_view)
            gen = dirty = None
            if sink is not None and err is None:
                try:
                    gen, dirty = engine._sculpt_dirty(args["node"], plan, before)
                except Exception:  # noqa: BLE001 - the field view still shows the stroke
                    gen = dirty = None
            return live, err, gen, dirty, plan.get("target") or shown

        def apply(result):
            if self.stroke is not drawn or not self.active:
                return  # the stroke ended while this cooked: its command's cook replaces the view
            live, err, gen, dirty, layer = result
            if err:
                return
            if live is not None:
                self.view.overlay_field = live
            if sink is not None and gen is not None:
                self._preview_gen = gen
                sink(layer, gen, dirty)
            self.view.update()
            if self._preview_wanted:
                self._want_preview()

        win.geo_jobs.submit("sculpt", work, apply)

    def _base_bounds(self):
        f = self.engine.field(self.base) if self.base else self.field()
        if f is None:
            return np.zeros(3), np.zeros(3)
        return (np.asarray(b, float) for b in f.bounds())

    # -- joints (proportions) ----------------------------------------------------------------------------------
    def joints(self) -> list[tuple[str, np.ndarray, str | None]]:
        """(joint, posed world position, parent joint) of a Character Body under the stack."""
        if not self.info.get("body") or not self.base:
            return []
        from ..core.sculpt_nodes import body_of

        f = self.engine.field(self.base)
        b = body_of(f) if f is not None else None
        if b is None:
            return []
        sk = b.state.ch.skeleton
        out = []
        for j, name in enumerate(sk.joints):
            par = sk.parents[j]
            if par < 0:
                continue
            out.append((name, b.state.world[j][:3, 3].copy(), sk.joints[par]))
        return out

    def joint_at(self, pos: QPointF) -> tuple | None:
        best = None
        for name, p, par in self.joints():
            xy, z = self._project(p[None])
            if z[0] <= 0:
                continue
            d = math.hypot(xy[0, 0] - pos.x(), xy[0, 1] - pos.y())
            if d < 10 and (best is None or d < best[0]):
                best = (d, name, p, par)
        return None if best is None else best[1:]

    def _drag_joint(self, pos: QPointF) -> None:
        jd = self.joint_drag
        if jd is None:
            return
        a, b = jd["a"], jd["b"]
        axis = b - a
        L0 = float(np.linalg.norm(axis))
        now = self._on_plane(pos, b)
        L = float((now - a) @ (axis / max(L0, 1e-9)))
        jd["scale"] = float(np.clip(jd["start"] * L / max(L0, 1e-9), 0.25, 4.0))
        jd["now"] = pos
        if self.overlay is not None:
            self.overlay.update()

    def _end_joint(self) -> None:
        jd, self.joint_drag = self.joint_drag, None
        if jd is None or not self.base or jd["scale"] == jd["start"]:  # a click on a handle changes nothing
            return
        p = self.engine.scene.graph["nodes"][self.base]["params"]
        lengths = json.loads(p.get("lengths") or "{}")
        lengths[jd["parent"]] = round(jd["scale"], 4)
        self.win.send_args("set_node_param", {"name": self.base, "param": "lengths",
                                              "value": json.dumps(lengths, sort_keys=True)})  # fmt: skip

    # -- results ---------------------------------------------------------------------------------------------------
    def on_done(self, name: str, result) -> None:
        if name == "sculpt_stroke" and self._own_strokes > 0:
            self._own_strokes -= 1
            if isinstance(result, dict):
                self.layer = result.get("layer", self.layer)
        if not self.active:
            return
        if name in SCULPT_COMMANDS and name not in SCULPT_READS or name in OTHER_EDITS:
            if self.node() is None:
                self.win.edit_mode.set_mode("object")
                return
            self.refresh()
            self.load_marks()

    def on_failed(self, message: str) -> None:
        if message.split(":", 1)[0] == "sculpt_stroke" and self._own_strokes > 0:
            self._own_strokes -= 1
        if message.split(":", 1)[0] in SCULPT_COMMANDS:
            self.win.notice(message.split(":", 1)[-1].strip(), 6000)

    # -- drawing -------------------------------------------------------------------------------------------------
    def paint(self, p: QPainter, w: int, h: int) -> None:
        if not self.active:
            return
        p.setPen(QPen(col("edit.select", 0.55), 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        self.view.mode_frame(p)
        for name, at, _par in self.joints():
            xy, z = self._project(at[None])
            if z[0] <= 0:
                continue
            c = QPointF(xy[0, 0], xy[0, 1])
            p.setPen(QPen(col("edit.keyline", 0.8), 3))
            p.drawEllipse(c, 5, 5)
            p.setPen(QPen(col("text.hi", 0.9), 1.5))
            p.drawEllipse(c, 5, 5)
            if self.joint_drag is not None and self.joint_drag["joint"] == name:
                self._label(p, f"{self.joint_drag['parent']} ×{self.joint_drag['scale']:.2f}", c + QPointF(10, -10))
        self._paint_marks(p)
        g, tool = self.gesture, self.tool
        if g is not None and len(g) > 1 and tool is not None:
            pts = g
            if GESTURES[tool][0] in ("box", "line"):
                a, b = g[0], g[-1]
                pts = [a, b] if tool == "line_project" else [a, QPointF(b.x(), a.y()), b, QPointF(a.x(), b.y()), a]
            elif len(g) > 2:
                pts = [*g, g[0]]
            trim = tool.startswith("trim") or tool == "line_project"
            p.setPen(QPen(col("edit.keyline", 0.8), 3))
            for a, b in zip(pts[:-1], pts[1:], strict=True):
                p.drawLine(a, b)
            p.setPen(QPen(col("edit.select" if trim else "text.hi", 0.95), 1.4, Qt.PenStyle.DashLine))
            for a, b in zip(pts[:-1], pts[1:], strict=True):
                p.drawLine(a, b)
            self._label(p, GESTURES[tool][1], pts[-1] + QPointF(8, 8))
        s = self.stroke
        if s is not None and len(s["screen"]) > 1:
            p.setPen(QPen(col("edit.select", 0.8), 1.5))
            for a, b in zip(s["screen"][:-1], s["screen"][1:], strict=True):
                p.drawLine(a, b)
        at = self.hover if self.adjust is None else self.adjust["press"]
        if at is not None and self.tool is not None and self.adjust is None:
            self._label(p, GESTURES[self.tool][1], at + QPointF(12, 12))  # a gesture tool: no brush ring
            at = None
        if at is not None and self.joint_drag is None:
            r = self.radius_px
            ring = QPen(col("edit.keyline", 0.67), 3)
            p.setPen(ring)
            p.drawEllipse(at, r, r)
            p.setPen(QPen(col("text.hi", 0.95), 1.4))
            p.drawEllipse(at, r, r)
            p.setPen(QPen(col("text.hi", 0.5), 1.0))
            p.drawEllipse(at, r * self.strength, r * self.strength)  # the strength cue: the inner ring
            tissue = TISSUE_WORDS.get(self.tissue, self.tissue) if self.info.get("body") else ""
            word = f"{BRUSH_WORDS[self.brush]}" + (f" · {tissue}" if tissue else "")
            if self.adjust is not None:
                word = (f"Radius {self.radius_px:.0f} px" if self.adjust["what"] == "radius"
                        else f"Strength {self.strength:.2f}")  # fmt: skip
            self._label(p, word, at + QPointF(r * 0.72, r * 0.72))
        if (self.symmetry or self.radial > 1) and self.hover_world is not None:
            xy, z = self._project(self.ghosts(self.hover_world))
            p.setBrush(Qt.BrushStyle.NoBrush)  # the label above leaves its fill set
            p.setPen(QPen(col("text.hi", 0.45), 1.0, Qt.PenStyle.DashLine))
            for (x, y), depth in zip(xy, z, strict=True):  # where the stroke's copies will land
                if depth > 0:
                    p.drawEllipse(QPointF(x, y), self.radius_px * 0.6, self.radius_px * 0.6)

    def _label(self, p: QPainter, text: str, at: QPointF) -> None:
        from .stage.components import ui_font

        p.setFont(ui_font("size.xs"))
        fm = p.fontMetrics()
        r = QRectF(at.x(), at.y(), fm.horizontalAdvance(text) + 10, fm.height() + 4)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(col("edit.keyline", 0.8))
        p.drawRoundedRect(r, 3, 3)
        p.setPen(col("text.hi"))
        p.drawText(r, Qt.AlignmentFlag.AlignCenter, text)

    # -- events -------------------------------------------------------------------------------------------------
    KEYS = {Qt.Key.Key_F, Qt.Key.Key_M, Qt.Key.Key_X, Qt.Key.Key_Tab, Qt.Key.Key_Escape, Qt.Key.Key_Space,
            Qt.Key.Key_N, *TISSUE_KEYS}  # fmt: skip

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
            return self._key(e)
        if t == QEvent.Type.MouseButtonPress and e.button() == Qt.MouseButton.LeftButton:
            return self._press(e)
        if t == QEvent.Type.MouseMove:
            return self._move(e)
        if t == QEvent.Type.MouseButtonRelease and e.button() == Qt.MouseButton.LeftButton:
            return self._release(e)
        if t == QEvent.Type.Resize and self.overlay is not None:
            self.overlay.setGeometry(self.view.rect())
        return False

    def _ours(self, e) -> bool:
        k, mods = e.key(), e.modifiers()
        if k not in self.KEYS:
            return False
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        if ctrl or mods & Qt.KeyboardModifier.AltModifier:
            return False
        if k == Qt.Key.Key_Space:
            return bool(mods & Qt.KeyboardModifier.ShiftModifier)
        return True

    def _key(self, e) -> bool:
        if not self._ours(e):
            return False
        k = e.key()
        shift = bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if k == Qt.Key.Key_Escape:
            if self.adjust is not None:
                self.radius_px, self.strength = self.adjust["start"]
                self.adjust = None
            self.stroke = None
            self.refresh()
        elif k == Qt.Key.Key_Tab:
            self.win.edit_mode.set_mode("object")
        elif k == Qt.Key.Key_F:
            at = self.hover or self.view.view_middle()
            self.adjust = {"what": "strength" if shift else "radius", "press": at,
                           "start": (self.radius_px, self.strength)}  # fmt: skip
        elif k == Qt.Key.Key_Space:
            self.show_pie()
        elif k == Qt.Key.Key_M:
            self.set_brush("mask" if self.brush != "mask" else "draw")
        elif k == Qt.Key.Key_X:
            self.toggle_symmetry("x")
        elif k == Qt.Key.Key_N:
            self.new_layer()
        elif k in TISSUE_KEYS:
            self.set_tissue(TISSUE_KEYS[k])
        if self.overlay is not None:
            self.overlay.update()
        return True

    @staticmethod
    def _pressure(e) -> float:
        try:
            pr = float(e.points()[0].pressure())
        except Exception:  # noqa: BLE001 - a plain mouse event
            return 1.0
        return pr if 0.0 < pr <= 1.0 else 1.0

    def _press(self, e) -> bool:
        pos = QPointF(e.position())
        if self.adjust is not None:
            self.adjust = None
            self.refresh()
            return True
        j = self.joint_at(pos)
        if j is not None:
            name, at, par = j
            sk_pts = {n: p for n, p, _ in self.joints()}
            a = sk_pts.get(par)
            if a is None:
                from ..core.sculpt_nodes import body_of

                b = body_of(self.engine.field(self.base))
                a = b.state.world[b.state.ch.skeleton.index(par)][:3, 3]
            lengths = json.loads(self.engine.scene.graph["nodes"][self.base]["params"].get("lengths") or "{}")
            self.joint_drag = {"joint": name, "parent": par, "a": np.asarray(a, float), "b": at,
                               "start": float(lengths.get(par, 1.0)), "scale": float(lengths.get(par, 1.0)),
                               "now": pos}  # fmt: skip
            return True
        if self.tool is not None:  # a gesture: drawn anywhere on the view
            self.gesture = [pos]
            if self.overlay is not None:
                self.overlay.update()
            return True
        if not self.begin(pos, e.modifiers(), self._pressure(e)):
            return False  # empty space: the view orbits as usual
        if self.overlay is not None:
            self.overlay.update()
        return True

    def _move(self, e) -> bool:
        pos = QPointF(e.position())
        self.hover = pos
        if self.adjust is not None:
            a = self.adjust
            dx = math.hypot(pos.x() - a["press"].x(), pos.y() - a["press"].y())
            if a["what"] == "radius":
                self.radius_px = float(np.clip(dx, 4.0, 600.0))
            else:
                self.strength = float(np.clip(dx / max(self.radius_px, 1.0), 0.0, 1.0))
            if self.overlay is not None:
                self.overlay.update()
            return True
        if self.joint_drag is not None:
            self._drag_joint(pos)
            return True
        if self.gesture is not None:
            self.gesture.append(pos)
            if self.overlay is not None:
                self.overlay.update()
            return True
        if self.stroke is not None:
            self.extend(pos, self._pressure(e))
            if self.overlay is not None:
                self.overlay.update()
            return True
        if not self._hover_queued:  # one trace at a time: moves that come while it waits share it
            self._hover_queued = True
            QTimer.singleShot(30, self, self._hover_world)
        if self.overlay is not None:
            self.overlay.update()
        return False

    def _hover_world(self) -> None:
        self._hover_queued = False
        if self.hover is not None and (self.symmetry or self.radial > 1) and self.active:
            self.hover_world = self._hit(self.hover)
            if self.overlay is not None:
                self.overlay.update()

    def _release(self, e) -> bool:
        if self.joint_drag is not None:
            self._end_joint()
            return True
        if self.gesture is not None:
            pts, self.gesture = self.gesture, None
            self.send_gesture(pts)
            if self.overlay is not None:
                self.overlay.update()
            return True
        if self.stroke is not None:
            self.finish()
            return True
        return False

    def describe(self) -> dict:
        return {"active": self.active, "brush": self.brush, "tool": self.tool, "radius_px": self.radius_px,
                "strength": self.strength, "stabilize": self.stabilize, "jitter": self.jitter,
                "tile_count": self.tile_count, "radial": self.radial, "radial_axis": self.radial_axis,
                "project_onto": self.targets(), "health": self.health,
                "tissue": self.tissue, "layer": self.layer, "symmetry": self.symmetry, "layers": self.layers,
                "body": bool(self.info.get("body"))}  # fmt: skip
