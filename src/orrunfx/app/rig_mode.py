# SPDX-License-Identifier: GPL-3.0-or-later
"""Rig mode (hands-on modelling R1): joints on a field model by hand, posed and keyed in the viewport.

Pick the Rig segment in the top arm (or Ctrl+Tab). The displayed field gets a Rig and a Pose node if it has none.

- **Parts**: click a part (Shift adds), **B** binds the picked parts into one body: they move together.
- **Joints**: **J**, then click a pin, a seam or a face: the joint snaps to the field's exact axis (a cylinder's
  axis, a seam's line, a face's normal) and hangs the picked body on the part you clicked (or on the world). A
  small pie offers the kinds, the snapped one first.
- **Pose**: drag a gizmo's needle (Shift fine); **I** keys the picked joint (or all), **Alt+R** and **Alt+G** clear
  turning and sliding joints; **P** flips Kinematic and Physical; **X** removes the picked joint; **L** hides labels.

Gizmos (bible: readable on any part): a dark halo under everything, the limit range as a filled wedge (an arc
for turning joints, a ruler for sliding ones and rams), and a needle at the joint's value. The needle and wedge
are white; they turn amber only at a limit, with the word "at limit" beside them, never colour alone. Each body
wears a labelled tag (its name and the joint it rides), with a tint swatch. Cyan is used only for live values.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from ..core import object_commands as OC
from ..core import scene_objects as SO
from ..rig import solve as K
from ..rig import spec as S
from ..rig.commands import RIG_COMMANDS, RIG_READS
from .rig_bones import TOOL_WORDS, BoneTools
from .theme import TOKENS
from .stage import dialogs as DLG

GIZMO_PX = 46.0  # hinge arc radius on screen
RULER_MAX = 0.6  # m of a slider's ruler drawn when it has no limits
PICK_PX = 18.0
PART_TINTS = ("rig.part.0", "rig.part.1", "rig.part.2", "rig.part.3", "rig.part.4", "rig.part.5")
RIG_NOTE = ("Rig mode · 1 Edit 2 Pose 3 Weights · E bone (drag: chain) · click parts, B bind · J joint at a pin · "
            "drag to pose · I key · F IK/FK · A auto bind · P physical · Tab: Object mode")  # fmt: skip
KIND_ITEMS = (("hinge", "Hinge"), ("slider", "Slider"), ("ball", "Ball"), ("fixed", "Fixed"), ("screw", "Screw"),
              ("spring", "Spring"))  # fmt: skip
STATE_GLYPH = {"ok": "✓", "near limit": "◔", "at limit": "⊣", "open": "○", "stalled": "⊘", "broken": "✕",
               "at motor limit": "◑", "out of reach": "○"}  # fmt: skip


def col(key: str, alpha: float | None = None) -> QColor:
    from .stage.paint import colour

    c = QColor(colour(str(TOKENS[key])))
    if alpha is not None:
        c.setAlphaF(alpha)
    return c


def perp(u: np.ndarray) -> np.ndarray:
    v = np.cross(u, [1.0, 0, 0] if abs(u[0]) < 0.9 else [0, 1.0, 0])
    return v / np.linalg.norm(v)


class RigOverlay(QWidget):
    """The see-through layer over the view where Rig mode draws."""

    def __init__(self, viewport: QWidget, mode: RigMode):
        super().__init__(viewport)
        self.setObjectName("rigOverlay")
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


class RigMode(QObject, BoneTools):
    """Rig mode's state, keys and clicks; MainWindow owns one (``win.rig_mode``). The bone sub-tools (Build, Pose,
    Weights: R2a) are in ``rig_bones.BoneTools``."""

    changed = Signal()

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.active = False
        self.rig_node: str | None = None
        self.pose_node: str | None = None
        self.thing: str | None = None  # the object in Rig mode; its Rig and Pose nodes are made by the first tool that needs them
        self._then = None  # the tool that waits for them
        self.joint: str | None = None  # the picked joint
        self.parts: list[str] = []  # the picked parts
        self.came_with: list[str] = []  # the objects picked when Rig mode began
        self.hover: str | None = None  # a joint under the mouse
        self.labels = True
        self.placing = False  # J: waiting for a click on a pin, seam or face
        self.tag_joints: list[tuple[QRectF, str]] = []  # the tags drawn over the parts, and the joint each one names
        self.place_feature: str | None = None
        self.place_snap: dict | None = None
        self.drag: dict | None = None  # {joint, press, start, value, kind}
        self.info: dict = {}
        self.T: dict = {}
        self.x_mirror = False  # X-Axis Mirror (rig_bones.py)
        self.pie = None
        self.overlay: RigOverlay | None = None
        self._entering = False
        self.tool = "build"
        self.bone = None
        self.bone_placing = False
        self.bone_head = None
        self.stroke = None
        self.bone_drag = None

    _col = staticmethod(col)

    # -- hooking in ----------------------------------------------------------------------------------------
    @property
    def view(self):
        return self.win.viewport

    @property
    def engine(self):
        return self.win.engine

    def frame(self) -> float:
        return float(self.win.slider.value())

    def attach(self) -> None:
        self.overlay = RigOverlay(self.view, self)
        self.view.installEventFilter(self)
        prev = self.view.on_painted

        def painted(prev=prev):
            if prev is not None:
                prev()
            if self.active and self.overlay is not None:
                self.overlay.setGeometry(self.view.rect())
                self.overlay.update()

        self.view.on_painted = painted

    # -- entering and leaving --------------------------------------------------------------------------------
    def enter(self) -> bool:
        """Rig mode on the displayed field. False if refused. Opening it changes nothing in the scene: Rig and Pose nodes are made by the
        first tool that needs them (``ready``)."""
        g = self.engine.scene.graph
        n = g.get("display")
        whole, inside = SO.of_node(g, n), SO.parents(g)
        while whole in inside:  # a part picked in the list: its joints are in the object it was joined into
            whole = inside[whole]
        if whole is not None and whole != SO.of_node(g, n) and (end := SO.end_of(g, whole)):
            self.win.ops.select(whole)
            n = end
        self.came_with = list(self.win.ops.several())  # what was picked: Join Parts makes one model of it

        def refuse(why: str) -> bool:
            picked = (self.win.selected, self.win.selected_node)
            self.win.refuse(why, lambda: not self.active and self.engine.scene.graph.get("display") == n
                            and (self.win.selected, self.win.selected_node) == picked)
            return False

        if n not in g.get("nodes", {}):
            return refuse("Rig mode works on a solid shape, and none is selected: add one (Add > Shape) or click one first")
        t = g["nodes"][n]["type"]
        if t in ("rig", "rig_pose"):
            try:
                self.rig_node, self.pose_node = self.engine._rig_nodes(n)
            except Exception as e:  # noqa: BLE001 - CommandError: a Pose node with nothing wired in
                return refuse(str(e))
            if self.pose_node is None:
                self.win.send_args("rig_add", {"node": n})
                self._entering = True
        else:
            if self.engine.field(n, frame=self.frame()) is None:
                return refuse(f"{self.win.ops.label(n)} is not a solid shape, so it takes no joints. Rig mode works on shapes from Add > Shape")
            self.rig_node = self.pose_node = None
            self._entering = False
        self._then = None
        self.thing = SO.of_node(g, n)
        self.active = True
        plain = self.plain_node()
        down = next((lk["to"] for lk in g.get("links", []) if lk["from"] == plain and g["nodes"][lk["to"]]["type"] == "rig"), None)
        if self.rig_node is None and (down is not None or g["nodes"][plain]["type"] in ("rig", "rig_pose")):
            self.rig_node, self.pose_node = self.engine._rig_nodes(down or plain)  # rigged, and moved after it
        if self.overlay is not None:
            self.overlay.setGeometry(self.view.rect())
            self.overlay.show()
            self.overlay.raise_()
        self.view.setFocus()
        self._note(True)
        self.refresh()
        self.win.notice(
            "Rig mode · click parts and B to bind · J then click a pin for a hinge · Tab: Object mode", 5000
        )
        return True

    def ready(self, then) -> bool:
        """Whether the model has its Rig and Pose nodes. If not they are made now, and ``then`` runs once they are there."""
        if self.rig_node and self.pose_node:
            return True
        self._then = then
        if not self._entering and self.active and (node := self.end_node()):
            self._entering = True
            self.win.send_args("rig_add", {"node": node})
        return False

    def leave(self) -> None:
        self.active = False
        self._then = None
        self.placing = False
        self.drag = None
        self.hover = None
        self.bone_placing, self.bone_head, self.stroke, self.bone_drag = False, None, None, None
        self.bone_more, self.bone_why = False, ""
        if self.overlay is not None:
            self.overlay.hide()
        self._note(False)
        box = getattr(self.win, "rig_panel", None)
        if box is not None:
            box.hide()

    _note_before: str | None = None

    def _note(self, on: bool) -> None:
        st = getattr(self.win, "stage", None)
        if st is None:
            return
        if on and self._note_before is None:
            self._note_before = st._note
            st.set_note(RIG_NOTE)
        elif not on and self._note_before is not None:
            st.set_note(self._note_before)
            self._note_before = None

    # -- reading ------------------------------------------------------------------------------------------------
    def refresh(self) -> None:
        """Re-read the rig and its pose at this frame."""
        self.info, self.T = {}, {}
        if self.active and self.pose_node:
            try:
                self.info = self.engine.rig_report(self.pose_node, frame=self.frame())
                from ..rig.nodes import pose_of

                got = pose_of(self.engine.field(self.pose_node, frame=self.frame())) or {}
                self.T = {**(got.get("T") or {}), **(got.get("extra") or {})}
            except Exception:  # noqa: BLE001 - a rig mid-edit or a node that does not cook: the box says so
                self.info = {}
            if self.joint and self.joint not in {j["id"] for j in self.info.get("joints", [])}:
                self.joint = None
            if self.bone and self.bone not in (self.info.get("bones") or {}):
                self.bone = None
        st = getattr(self.win, "stage", None)
        if st is not None and self.active:
            st.set_mode("rig", f"Rig · {TOOL_WORDS[self.tool]} · {self.summary()}")
        box = getattr(self.win, "rig_panel", None)
        if box is not None:
            box.sync()
        if self.overlay is not None:
            self.overlay.update()
        self.changed.emit()

    def summary(self) -> str:
        if self.bone and self.joint in (None, self.bone):
            c = self.chain_of(self.bone)
            mode = f" · {self.chains()[c]['mode'].upper()}" if c else ""
            return f"{self.bone}{mode}"
        if self.joint:
            j = self.joint_spec(self.joint)
            return f"{S.WORDS.get(j['kind'], j['kind']) if j else ''} {self.joint}".strip()
        if self.parts:
            return f"{len(self.parts)} part{'s' if len(self.parts) != 1 else ''}: {', '.join(self.parts[:3])}"
        return self.info.get("story", "Rig") if self.joints() else "Not rigged yet"  # (the box says what to do about it)

    def joints(self) -> list[dict]:
        return list(self.info.get("joints") or [])

    def joint_spec(self, jid: str) -> dict | None:
        return next((j for j in self.joints() if j["id"] == jid), None)

    def row(self, jid: str) -> dict:
        return next((r for r in self.info.get("rows") or [] if r["id"] == jid), {})

    def body_of_part(self, part: str) -> str | None:
        return next((b for b, parts in (self.info.get("bodies") or {}).items() if part in parts), None)

    def _T(self, body: str | None) -> K.Xf:
        if not body or body == S.WORLD:
            return K.IDENT
        return self.T.get(body, K.IDENT)

    # -- geometry of the gizmos ---------------------------------------------------------------------------------
    def _project(self, pts) -> tuple[np.ndarray, np.ndarray]:
        v, C = self.view, self._carry()
        return v.project(np.asarray(pts, float) @ C[:3, :3].T + C[:3, 3])

    def root(self) -> str | None:
        """The rigged model's node, or the model's own while it has no rig."""
        return self.pose_node or self.plain_node()

    def end_node(self) -> str | None:
        """The last node of the object in Rig mode (of the one it was joined into)."""
        g, key = self.engine.scene.graph, self.thing
        inside = SO.parents(g)
        while key in inside:
            key = inside[key]
        n = SO.end_of(g, key) if key is not None else g.get("display")
        return n if n in g.get("nodes", {}) else None

    def plain_node(self) -> str | None:
        """The node a rig would go after: the object's last one, before the steps that say where it is."""
        g, n = self.engine.scene.graph, self.end_node()
        nodes = g.get("nodes", {})
        while n is not None and OC.is_place(nodes[n]) and (up := next((lk["from"] for lk in g.get("links", []) if lk["to"] == n), None)):
            n = up
        return n

    def _carry(self) -> np.ndarray:
        """Where the object's own steps (its location, its keys) take the rigged model at this frame: bones and joints are kept in the
        model's own space."""
        from ..core import attach as AT

        scene = self.engine.scene
        g, end = scene.graph, scene.graph.get("display")
        root = self.root()
        if root in g["nodes"] and end != root and end in g["nodes"] and root in AT.chain(g, end):
            return AT.moved_after(g, root, end, self.frame(), float(scene.settings.fps))
        return np.eye(4)

    def _ray(self, pos: QPointF) -> tuple[np.ndarray, np.ndarray]:
        """The view ray under ``pos`` in the rigged model's own space."""
        o, d = (np.asarray(v, float) for v in self.view._ray(pos))
        C = self._carry()
        A = np.linalg.inv(C[:3, :3])
        d = A @ d
        return A @ (o - C[:3, 3]), d / np.linalg.norm(d)

    def _unit_px(self, at: np.ndarray) -> float:
        v = self.view
        _, z = self._project(at[None])
        size = abs(float(np.linalg.det(self._carry()[:3, :3]))) ** (1.0 / 3.0)
        return float(max(z[0], 1e-6) * 2.0 * math.tan(0.5 * v.camera.fov) / v.view_height()) / max(size, 1e-9)

    def gizmo(self, j: dict) -> dict | None:
        """World points of a joint's gizmo: ``centre``, ``wedge`` (limit range), ``needle`` (two points),
        ``ring`` or ``line``; None for joints with nothing to draw."""
        k = j["kind"]
        row = self.row(j["id"])
        if k in ("hinge", "screw"):
            Rp, tp = self._T(j.get("parent"))
            a = Rp @ np.asarray(j["anchor"], float) + tp
            u = Rp @ np.asarray(j["axis"], float)
            ref = Rp @ perp(np.asarray(j["axis"], float))
            side = np.cross(u, ref)
            r = GIZMO_PX * self._unit_px(a)
            lo, hi = row.get("limits") or S.default_limits(j)
            lo, hi = max(lo, -180.0), min(hi, 180.0)
            th = np.radians(np.linspace(lo, hi, 33))
            wedge = a + r * (np.cos(th)[:, None] * ref + np.sin(th)[:, None] * side)
            v = float(row.get("value") or 0.0)
            tv = np.radians(v)
            tip = a + r * 1.12 * (np.cos(tv) * ref + np.sin(tv) * side)
            return {"centre": a, "wedge": np.vstack([a, wedge, a]), "needle": np.stack([a, tip]), "axis": u,
                    "value": f"{v:+.1f}°"}  # fmt: skip
        if k in ("slider", "spring"):
            Rp, tp = self._T(j.get("parent"))
            a = Rp @ np.asarray(j["anchor"], float) + tp
            u = Rp @ np.asarray(j["axis"], float)
            lo, hi = row.get("limits") or (-RULER_MAX, RULER_MAX)
            lo, hi = max(lo, -RULER_MAX), min(hi, RULER_MAX)
            v = float(row.get("value") or 0.0)
            return {"centre": a, "ruler": np.stack([a + lo * u, a + hi * u]), "needle": np.stack([a, a + v * u]),
                    "axis": u, "value": f"{v * 1000:+.1f} mm"}  # fmt: skip
        if k == "piston":
            a = K.apply(self._T(j["a"].get("body")), j["a"]["point"])
            b = K.apply(self._T(j["b"].get("body")), j["b"]["point"])
            d = b - a
            L = float(np.linalg.norm(d))
            u = d / max(L, 1e-9)
            lo, hi = row.get("limits") or (0.0, L)
            return {"centre": b, "ruler": np.stack([a + lo * u, a + hi * u]), "needle": np.stack([a, b]), "axis": u,
                    "value": f"{L * 1000:.0f} mm"}  # fmt: skip
        if k == "ball":
            a = K.apply(self._T(j.get("parent")), j["anchor"])
            return {"centre": a, "ring": True, "value": ""}
        if k == "pin":
            return {"centre": K.apply(self._T(j["a"].get("body")), j["a"]["point"]), "ring": True, "value": ""}
        if k in ("gear", "belt", "rack"):
            ends = []
            for key in ("driver", "driven"):
                o = self.joint_spec(j[key])
                if o is not None and "anchor" in o:
                    ends.append(K.apply(self._T(o.get("parent")), o["anchor"]))
            if len(ends) == 2:
                return {"centre": 0.5 * (ends[0] + ends[1]), "line": np.stack(ends), "value": ""}
        return None

    def joint_at(self, pos: QPointF) -> str | None:
        best = None
        for j in self.joints():
            gz = self.gizmo(j)
            if gz is None:
                continue
            pts = [gz["centre"]] + ([gz["needle"][1]] if "needle" in gz else [])
            xy, z = self._project(np.stack(pts))
            pen = 0.0 if j["id"] in self.info.get("free", []) else 6.0  # a joint you can pose wins a tie
            for (x, y), zz in zip(xy, z, strict=True):
                if zz <= 0.01:
                    continue
                d = math.hypot(x - pos.x(), y - pos.y()) + pen
                if d <= PICK_PX and (best is None or d < best[0]):
                    best = (d, j["id"])
        return None if best is None else best[1]

    # -- picking parts and features -------------------------------------------------------------------------------
    def _pick(self, pos: QPointF, mode: str) -> str | None:
        f = self.engine.field(self.root(), frame=self.frame()) if self.root() else None
        if f is None:
            return None
        from ..fields import select as SEL
        from ..fields.model import FieldError

        o, d = self._ray(pos)
        try:
            return SEL.pick(f, o, d, mode).name
        except (FieldError, KeyError, ValueError):
            return None

    # -- acting --------------------------------------------------------------------------------------------------
    def send(self, cmd: str, **args) -> None:
        if not self.pose_node:
            return
        self.win.send_args(cmd, {"node": self.pose_node, **args})

    def parts_there(self) -> list[str]:
        """The parts of the model in Rig mode, which joints go between."""
        try:
            f = self.engine.field(self.root(), frame=self.frame()) if self.root() else None
        except Exception:  # noqa: BLE001 - it does not cook: the status says so
            return []
        return [] if f is None else list(f.shapes())

    def why_no_joints(self) -> str:
        """What stands between this model and its first joint; it stays in the box until that is done."""
        ops, parts = self.win.ops, self.parts_there()
        if self.bone_placing:
            head = f"{self.bone_why}. " if self.bone_why else ""
            if self.bone_head is not None:
                return f"{head}Now click where the bone ends (Esc: stop)"
            if self.bone:
                return f"{head}Click where the next bone ends: it starts at {self.bone}'s tail (Esc: stop)"
            return f"{head}Drag along the parts for a bone in each, or click where one bone starts and then where it ends (Esc: stop)"
        if self.placing:
            return f"Now click the edge, pin or face {self.win.ops.label(self.parts[0])} turns on (Esc: stop)"
        if len(parts) == 1:
            more = "press Join Parts first" if self.can_join() else "add another shape first"
            return f"Press Bone and click along {ops.label(self.root()).split(' · ')[0]} to give it bones. For a hinge or another joint between parts, {more}"
        if not self.parts:
            return "Not rigged yet: click the part that moves, or press Bone and drag along the parts"
        return f"Now press J, then click the edge or pin {self.win.ops.label(self.parts[0])} turns on"

    def model(self) -> str | None:
        """The object in Rig mode, whatever is picked now."""
        key, inside = SO.of_node(self.engine.scene.graph, self.root()), SO.parents(self.engine.scene.graph)
        while key in inside:
            key = inside[key]
        return key

    def can_join(self) -> list[str]:
        """The other solid shapes that can become parts of this model: those picked before Rig mode, else all there are."""
        key = self.model()
        there = [] if key is None else [k for k, _name in self.win.ops.others(key)]
        return [k for k in there if k in self.came_with] or there

    def join_parts(self) -> None:
        """Join Parts: with several shapes picked before Rig mode, those; else a list to choose from."""
        ops = self.win.ops
        key, more = self.model(), self.can_join()
        if key is None or not more:
            self.win.notice("There is no other solid shape to join it with: Add > Shape makes one", 5000)
        elif set(more) <= set(self.came_with):
            ops.join([*more, key])
        else:
            def fill(m) -> None:
                if len(more) > 1:
                    m.addAction("All", lambda: ops.join([*more, key]))
                    m.addSeparator()
                for k in more:
                    m.addAction(ops.label(k), lambda k=k: ops.join([k, key]))
            ops.popup(fill)

    def rig_parts(self) -> None:
        """Rig Parts: fit the ready wheel set or a saved part to this model, or save this one's joints."""
        if not self.ready(self.rig_parts):
            return
        try:
            parts = self.engine.rig_part_list()["parts"]
        except Exception as e:  # noqa: BLE001 - a library folder that can't be read
            self.win.notice(str(e), 6000)
            return

        def fill(m) -> None:
            for p in parts:
                a = m.addAction(p["name"], lambda p=p: self.send("rig_part_add", part=p["part"]))
                a.setToolTip(p.get("problem") or p.get("about") or "Fits its joints to this model")
                a.setEnabled("problem" not in p)
            m.addSeparator()
            save = m.addAction("Save Joints to Library…", self.save_part)
            save.setEnabled(bool(self.info.get("joints")))
        self.win.ops.popup(fill)

    def save_part(self) -> None:
        """The whole rig, or only the bodies of the picked parts, under a name in the Library."""
        name = DLG.ask_name(self.win, "Save Rig Part", "Name", go="Save", words="It goes into the Library, with its joints and their settings.")
        if name:
            bodies = list(dict.fromkeys(b for b in map(self.body_of_part, self.parts) if b))
            self.send("rig_part_save", name=name, **({"bodies": bodies} if bodies else {}))

    def bind(self) -> None:
        """B: the picked parts become one body (named after the first part, or the body it is already in)."""
        if not self.parts:
            self.win.notice("Click the parts that move together first (Shift adds), then B", 4000)
            return
        if not self.ready(self.bind):
            return
        body = self.body_of_part(self.parts[0]) or self.parts[0]
        have = (self.info.get("bodies") or {}).get(body, [])
        self.win.send_args("rig_body", {"node": self.rig_node, "body": body,
                                        "parts": list(dict.fromkeys([*have, *self.parts]))})  # fmt: skip

    def parent(self) -> None:
        """Ctrl+P: hang the picked parts on another. With several picked, the last one is offered first, as their parent."""
        if not self.parts:
            self.win.notice("Click the part to hang on another first; Shift+click the other one", 5000)
            return
        if not self.ready(self.parent):
            return
        kids, last = self.parts[:-1], self.parts[-1]

        def fill(m) -> None:
            m.setToolTipsVisible(True)
            if kids:
                m.addAction(self.named(last), lambda: self.parent_to(last, kids)).setToolTip("The part picked last carries the others")
                m.addSeparator()
            for p in [p for p in self.parts_there() if p not in self.parts][:60]:
                m.addAction(self.named(p), lambda p=p: self.parent_to(p)).setToolTip("The picked parts go where this one goes")
            for b in [b for b in S.bones(self.engine._rig(self.rig_node)) if b not in self.parts][:60]:
                m.addAction(f"{b} (bone)", lambda b=b: self.parent_to(b)).setToolTip("The picked parts go where this bone goes")
            m.addSeparator()
            m.addAction("Nothing", lambda: self.parent_to(S.WORLD)).setToolTip("Let go of what they hang on")
        self.win.ops.popup(fill)

    def parent_to(self, to: str, kids: list[str] | None = None) -> None:
        self.win.send_args("rig_parent", {"node": self.rig_node, "parts": list(kids or self.parts), "to": to})

    def _picked_parts(self) -> list[str]:
        """The part picked in the object list, when none was clicked in the view."""
        got, there = self.win.ops.current(), self.parts_there()
        if got is None or got[0] == self.model():
            return []
        end = self.win.ops.end(got[0])
        return [] if end is None else [p for p in there if p == end or p in SO.upstream(self.engine.scene.graph, end)]

    def start_place(self) -> None:
        self.parts = self.parts or self._picked_parts()
        if not self.parts:
            self.win.notice("Pick the part to hang first (click it), then J and click its pin, seam or face", 5000)
            return
        if not self.ready(self.start_place):
            return
        self.placing = True
        self.win.notice(
            "Click a pin (hinge on its axis), a seam (hinge along it) or a face (slider) · Esc cancels", 5000
        )
        self.refresh()

    def _hover_place(self, pos: QPointF) -> None:
        name = self._pick(pos, "edge") or self._pick(pos, "face")
        if name != self.place_feature:
            self.place_feature = name
            self.place_snap = None
            if name and self.rig_node:
                try:
                    self.place_snap = self.engine.rig_snap(self.rig_node, name)
                except Exception:  # noqa: BLE001 - a feature the snap can't use
                    self.place_snap = None
            if self.overlay is not None:
                self.overlay.update()

    def place(self, pos: QPointF) -> None:
        """Click while placing: the kinds pie, the snapped kind first."""
        self._hover_place(pos)
        snap = self.place_snap
        if snap is None:
            self.win.notice("Nothing to snap to there: click a pin, a seam or a flat face", 4000)
            return
        first = snap["kind"] if snap["kind"] in dict(KIND_ITEMS) else "hinge"
        items = [(first, dict(KIND_ITEMS)[first] + " (snapped)")] + [(k, w) for k, w in KIND_ITEMS if k != first]
        from .edit_mode import PieMenu

        self.pie = PieMenu(self.view, "Joint", items, first)
        feature = self.place_feature
        self.pie.chosen.connect(lambda k, f=feature: self.add_joint(k, f))
        self.pie.popup(pos)

    def add_joint(self, kind: str, feature: str | None) -> None:
        self.placing = False
        if not feature or not self.rig_node:
            return
        child = self.body_of_part(self.parts[0]) if self.parts else None
        if child is None and self.parts:  # bind the picked parts first: one body, then the joint
            child = self.parts[0]
            self.win.send_args("rig_body", {"node": self.rig_node, "body": child, "parts": list(self.parts)})
        from ..fields import features as F

        owner_body = next((b for b in (self.body_of_part(o) for o in F.owners_of(feature)) if b and b != child), None)
        self.win.send_args("rig_joint", {"node": self.rig_node, "kind": kind, "parent": owner_body or "auto",
                                         "child": child, "at": feature, "id": child})  # fmt: skip

    def pose_value(self, jid: str, value) -> None:
        self.send("rig_pose_set", joint=jid, value=value, frame=self.frame())

    def key(self, every: bool = False) -> None:
        """Key the picked joint at this frame; with none picked, or ``every``, all that move."""
        self.send("rig_key", joints=[self.joint] if not every and self.joint and self.joint in self.info.get("free", []) else None,
                  frame=self.frame())  # fmt: skip

    def clear(self, what: str) -> None:
        self.send("rig_clear", what=what, joints=[self.joint] if self.joint else None)

    def toggle_physical(self) -> None:
        mode = "kinematic" if self.info.get("mode") == "physical" else "physical"
        self.send("rig_mode", mode=mode)

    def remove(self) -> None:
        if self.joint and self.rig_node:
            self.win.send_args("rig_joint_remove", {"node": self.rig_node, "id": self.joint})
            self.joint = None

    # -- results -------------------------------------------------------------------------------------------------
    def on_done(self, name: str, result) -> None:
        if name == "rig_add" and isinstance(result, dict) and self._entering:
            self._entering = False
            self.rig_node, self.pose_node = result.get("rig"), result.get("pose")
            then, self._then = self._then, None
            if then is not None and self.active:
                self.refresh()
                then()
        if name == "rig_joint" and isinstance(result, dict):
            j = result.get("joint") or {}
            self.joint = j.get("id", self.joint)
            if self.active and j.get("child"):
                on = "the base" if j.get("parent") in (None, S.WORLD) else self.named(j["parent"])
                more = f", and {', '.join(self.named(b) for b in result['rehung'])} on it" if result.get("rehung") else ""
                self.win.notice(f"{self.named(j['child'])} turns on {on}{more}. Switch to Pose (2) and drag it to try", 7000)
        if name == "rig_parent" and isinstance(result, dict) and self.active:
            kids = ", ".join(self.named(b) for b in result["children"])
            on = result["parent"]
            self.win.notice(f"{kids} let go" if on == S.WORLD else f"{kids} now go{'es' if len(result['children']) == 1 else ''} where {self.named(on)} goes", 5000)
            self.parts = []
        if name in ("rig_bone", "rig_chain") and isinstance(result, dict):
            made = result.get("chain") or result.get("bones") or []
            if made:
                self.bone, self.joint = made[0 if name == "rig_bone" else -1], None  # (a bone's twin on the other side comes after it)
                if name == "rig_bone" and self.bone_more:  # as in Blender's E: the next click goes on from its tail
                    self.bone_placing, self.bone_more = True, False
            self._say_bound(result.get("bound") or {}, "1 bone" if len(result.get("bones") or []) == 1 else f"{len(result.get('bones') or [])} bones")
        if name == "rig_bind_auto" and isinstance(result, dict):
            self._say_bound(result.get("bound") or {}, "")
        if name == "rig_key" and isinstance(result, dict) and self.active:
            n = result["keyed"]
            n = [self.named(x) for x in n]
            self.win.notice(f"Keyed {', '.join(n) if len(n) < 4 else f'{len(n)} joints'} at frame {result['frame']:g}", 5000)
        if name == "rig_body" and isinstance(result, dict):
            self.parts = []
        if not self.active:
            return
        g = self.engine.scene.graph
        if self.pose_node and self.pose_node not in g.get("nodes", {}):  # its rig was undone, or it was deleted
            self.rig_node = self.pose_node = None
            self.refresh()
        if self.root() is None:  # nothing left to rig: back to Object mode
            self.win.edit_mode.set_mode("object")
            return
        if name == "rig_part_save" and isinstance(result, dict):
            self.win.notice(f"Saved {result['name']} with {len(result['joints'])} joints: Rig Parts fits it to any model", 6000)
        if name in RIG_COMMANDS and name not in RIG_READS or name in ("rig_part_add", "undo", "redo", "set_node_param", "join_objects", "load_scene",
                                                                      "new_scene", "frame"):  # fmt: skip
            self.refresh()

    def _say_bound(self, bound: dict, made: str) -> None:
        if not self.active:
            return
        names = ", ".join(self.win.ops.label(p).split(" · ")[0] for p in sorted(bound, key=lambda p: bound[p]["bone"]))
        if bound:
            text = f"{made}: " if made else ""
            self.win.notice(f"{text}{names if len(bound) < 5 else f'{len(bound)} parts'} now {'move' if len(bound) > 1 else 'moves'} with "
                            f"{'them' if len(set(v['bone'] for v in bound.values())) > 1 else next(iter(bound.values()))['bone']}", 7000)
        elif made:
            self.win.notice(f"{made} added, but it moves nothing yet. Click the shape it should move in Weights (3)", 9000)
        else:
            self.win.notice("Every part has its bone already. To change one: pick a bone, then click the part", 6000)

    def on_failed(self, message: str) -> None:
        if message.startswith("rig_add") and self._entering:
            self._entering = False
            self._then = None

    # -- drawing -------------------------------------------------------------------------------------------------
    _tags: list = []  # where this picture's labels are
    _told: set = set()  # the bodies that have one

    def paint(self, p: QPainter, w: int, h: int) -> None:
        if not self.active:
            return
        self._tags = []
        p.setPen(QPen(col("rig.frame", 0.6), 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        self.view.mode_frame(p)
        p.setClipRect(self.view.below_header(), Qt.ClipOperation.IntersectClip)  # bones and labels ran through the header's buttons
        self._told = set()
        if self.tool == "weights":
            self.paint_weights(p)
        elif self.labels:
            self._paint_tags(p)
        bones = self.bones()
        for j in self.joints():
            if j.get("child") in bones and j["kind"] in S.TREE and j["id"] != self.joint:
                continue  # a bone's own joint: the bone shows it
            self._paint_gizmo(p, j)
        self.paint_bones(p)
        self.paint_stroke(p)
        if self.placing and self.place_snap is not None:
            self._paint_snap(p)
        if self.drag is not None:
            j = self.joint_spec(self.drag["joint"])
            unit = "°" if j and j["kind"] in S.ANGULAR else " mm"
            v = self.drag["value"] * (1 if unit == "°" else 1000)
            self._tag(p, f"{self.drag['joint']}  {v:+.1f}{unit}", self.drag["now"], live=True)

    def _xy(self, pts) -> list[QPointF] | None:
        xy, z = self._project(pts)
        if (z <= 0.01).any():
            return None
        return [QPointF(float(a), float(b)) for a, b in xy]

    def _paint_gizmo(self, p: QPainter, j: dict) -> None:
        gz = self.gizmo(j)
        if gz is None:
            return
        row = self.row(j["id"])
        state = row.get("state", "ok")
        stop = state == "at limit"
        picked = j["id"] in (self.joint, self.hover)
        ink = col("rig.stop") if stop else col("rig.gizmo")
        halo = QPen(col("rig.halo"), 5.0 if picked else 4.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        pen = QPen(ink, 2.2 if picked else 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        if "wedge" in gz:
            pts = self._xy(gz["wedge"])
            if pts:
                p.setPen(QPen(col("rig.halo"), 3.0))
                p.setBrush(col("rig.stop", 0.22) if stop else col("rig.wedge"))
                p.drawPolygon(QPolygonF(pts))
                p.setPen(QPen(ink, 1.0))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPolyline(QPolygonF(pts[1:-1]))
        if "ruler" in gz:
            pts = self._xy(gz["ruler"])
            if pts:
                for pn in (halo, QPen(ink, 1.0)):
                    p.setPen(pn)
                    p.drawLine(pts[0], pts[1])
                    for q in pts:  # end ticks: the stroke's two stops
                        d = QPointF(pts[1].y() - pts[0].y(), pts[0].x() - pts[1].x())
                        n = max(math.hypot(d.x(), d.y()), 1e-6)
                        d = QPointF(d.x() / n * 6, d.y() / n * 6)
                        p.drawLine(q - d, q + d)
        if "line" in gz:
            pts = self._xy(gz["line"])
            if pts:
                p.setPen(halo)
                p.drawLine(pts[0], pts[1])
                p.setPen(QPen(ink, 1.2, Qt.PenStyle.DashLine))
                p.drawLine(pts[0], pts[1])
        if "needle" in gz:
            pts = self._xy(gz["needle"])
            if pts:
                for pn in (halo, pen):
                    p.setPen(pn)
                    p.drawLine(pts[0], pts[1])
        c = self._xy(gz["centre"][None])
        if c:
            r = 5.0 if picked else 4.0
            p.setPen(QPen(col("rig.halo"), 2.5))
            p.setBrush(ink)
            p.drawEllipse(c[0], r, r)
            if gz.get("ring"):
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(halo)
                p.drawEllipse(c[0], 12, 12)
                p.setPen(QPen(ink, 1.4))
                p.drawEllipse(c[0], 12, 12)
            if picked or stop or state not in ("ok", "near limit"):
                word = "" if state == "ok" else f" · {state}"
                self._tag(p, f"{self.named(j['id'])} {gz.get('value', '')}{word}", c[0], live=bool(gz.get("value")))

    def _paint_snap(self, p: QPainter) -> None:
        s = self.place_snap
        if s is None:
            return
        a, u = np.asarray(s["anchor"], float), np.asarray(s["axis"], float)
        owner = self.body_of_part(s["shape"])
        R, t = self._T(owner)
        a, u = R @ a + t, R @ u
        L = 60 * self._unit_px(a)
        pts = self._xy(np.stack([a - L * u, a + L * u]))
        if pts:
            p.setPen(QPen(col("rig.halo"), 5))
            p.drawLine(pts[0], pts[1])
            p.setPen(QPen(col("rig.gizmo"), 2, Qt.PenStyle.DashLine))
            p.drawLine(pts[0], pts[1])
            self._tag(p, f"{s['kind']} · {s['why']}", pts[1], live=False)

    def _paint_tags(self, p: QPainter) -> None:
        bodies = self.info.get("bodies") or {}
        rides, rams = {}, set()
        moved_by: dict[str, str] = {}  # a body: the joint that moves it, picked by clicking the body's tag
        self.tag_joints = []
        for j in self.joints():
            if j["kind"] in S.TREE:
                moved_by[j["child"]] = j["id"]
                rides[j["child"]] = S.WORDS[j["kind"]] if j["id"] == j["child"] else f"{S.WORDS[j['kind']]} {self.named(j['id'])}"
            elif j["kind"] == "piston":
                rams |= {j.get("barrel"), j.get("rod")}
        f = self.engine.field(self.rig_node) if self.rig_node else None
        if f is None:
            return
        from ..fields import features as F

        r = f.recipe()
        for i, (b, parts) in enumerate(sorted(bodies.items())):
            if not parts or b in rams:  # a ram's barrel and rod: its ruler says what they are
                continue
            try:
                c = F.part(r, parts[0]).point
            except Exception:  # noqa: BLE001 - a part renamed upstream
                continue
            pts = self._xy(K.apply(self._T(b), c)[None])
            if not pts:
                continue
            if not self.view.below_header().contains(pts[0]):  # out of the picture: its label stood at the edge, pointing at nothing
                continue
            sel = any(x in self.parts for x in parts) or b == self.bone
            self._told.add(b)
            box = self._tag(p, f"{self.named(b)} · {rides.get(b, 'free')}", pts[0], live=False, swatch=PART_TINTS[i % len(PART_TINTS)],
                      strong=sel)  # fmt: skip
            if b in moved_by:
                self.tag_joints.append((box, moved_by[b]))

    def _tag(self, p: QPainter, text: str, at: QPointF, live: bool, swatch: str | None = None,
             strong: bool = False) -> QRectF:  # fmt: skip
        font = QFont(self.view.font())
        font.setPixelSize(max(12, int(TOKENS.get("size.xs", 12))))
        p.setFont(font)
        fm = p.fontMetrics()
        sw = 12 if swatch else 0
        tw = fm.horizontalAdvance(text) + 12 + (sw + 4 if sw else 0)
        th = fm.height() + 6
        vx, vy, vw, vh = self.view.below_header().getRect()
        x = min(max(vx + 4.0, at.x() + 10), vx + vw - tw - 4)
        y = min(max(vy + 4.0, at.y() - th - 6), vy + vh - th - 4)
        while (hit := next((r for r in self._tags if r.intersects(QRectF(x, y, tw, th))), None)) is not None and hit.bottom() + 2 + th < vy + vh:
            y = hit.bottom() + 2  # labels never lie on each other: this one goes under
        self._tags.append(QRectF(x, y, tw, th))
        p.fillRect(QRectF(x, y, tw, th), col("bg.panel"))
        p.setBrush(Qt.BrushStyle.NoBrush)  # the outline only: a brush left by the last shape would cover the text
        p.setPen(QPen(col("rig.frame") if strong else col("border.strong"), 1.5 if strong else 1))
        p.drawRect(QRectF(x, y, tw, th))
        tx = x + 6
        if swatch:
            p.fillRect(QRectF(tx, y + (th - sw) / 2, sw, sw), col(swatch))
            tx += sw + 4
        p.setPen(col("signal") if live else col("text"))
        p.drawText(QRectF(tx, y, tw, th), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)
        return QRectF(x, y, tw, th)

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
            return self._key(e)
        if t == QEvent.Type.MouseButtonPress and e.button() == Qt.MouseButton.LeftButton:
            self.view.setFocus(Qt.FocusReason.MouseFocusReason)  # the next key is Rig mode's (before: a pie takes it on)
            return self._press(e)
        if t == QEvent.Type.MouseMove:
            return self._move(e)
        if t == QEvent.Type.MouseButtonRelease and e.button() == Qt.MouseButton.LeftButton:
            return self._release(e)
        if t == QEvent.Type.Resize and self.overlay is not None:
            self.overlay.setGeometry(self.view.rect())
        return False

    KEYS = {Qt.Key.Key_B, Qt.Key.Key_J, Qt.Key.Key_I, Qt.Key.Key_P, Qt.Key.Key_X, Qt.Key.Key_Delete, Qt.Key.Key_L,
            Qt.Key.Key_Escape, Qt.Key.Key_Tab, Qt.Key.Key_R, Qt.Key.Key_G, Qt.Key.Key_1, Qt.Key.Key_2, Qt.Key.Key_3,
            Qt.Key.Key_E, Qt.Key.Key_M, Qt.Key.Key_F, Qt.Key.Key_A, Qt.Key.Key_K, Qt.Key.Key_S, Qt.Key.Key_D,
            Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight}  # fmt: skip
    WEIGHT_KEYS = {Qt.Key.Key_K, Qt.Key.Key_S, Qt.Key.Key_D, Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight}
    TOOL_KEYS = {Qt.Key.Key_1: "build", Qt.Key.Key_2: "pose", Qt.Key.Key_3: "weights"}

    def _ours(self, e) -> bool:
        k, mods = e.key(), e.modifiers()
        if k not in self.KEYS:
            return False
        if k in self.WEIGHT_KEYS and self.tool != "weights":
            return False  # soft weight keys only in Weights
        alt = bool(mods & Qt.KeyboardModifier.AltModifier)
        if mods & Qt.KeyboardModifier.ShiftModifier and k == Qt.Key.Key_I and not alt:
            return not mods & Qt.KeyboardModifier.ControlModifier  # Shift+I: an IK chain
        if k == Qt.Key.Key_P and mods == Qt.KeyboardModifier.ControlModifier:
            return True  # Ctrl+P: parent, here between parts
        if mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier):
            return False
        return alt if k in (Qt.Key.Key_R, Qt.Key.Key_G) and not self.bone else k in (Qt.Key.Key_R, Qt.Key.Key_G) or not alt

    def _key(self, e) -> bool:
        if not self._ours(e):
            return False
        k = e.key()
        if k == Qt.Key.Key_Escape:
            if self.drag is not None or self.bone_drag is not None or self.stroke is not None or self.wpaint:
                self.drag = self.bone_drag = self.stroke = self.wpaint = None
            elif self.placing or self.bone_placing:
                self.placing = self.bone_placing = False
                self.bone_head = None
            elif self.bone_more:
                self.bone_more = False
            else:
                self.joint, self.parts, self.bone = None, [], None
            self.refresh()
        elif k in self.TOOL_KEYS:
            self.set_tool(self.TOOL_KEYS[k])
        elif k == Qt.Key.Key_E:
            self.start_bone()
        elif k == Qt.Key.Key_I and e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.add_ik()
        elif k == Qt.Key.Key_M and self.tool == "weights" and self.soft():
            self.mirror_weights()
        elif k == Qt.Key.Key_M:
            self.mirror()
        elif k == Qt.Key.Key_K:
            self.lock_bone()
        elif k == Qt.Key.Key_S:
            self.smooth_weights()
        elif k == Qt.Key.Key_D:
            self.switch_deform()
        elif k in (Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight):
            self.size_brush(k == Qt.Key.Key_BracketRight)
        elif k == Qt.Key.Key_F:
            self.ik_fk()
        elif k == Qt.Key.Key_A:
            self.auto_bind()
        elif k == Qt.Key.Key_Tab:
            self.win.edit_mode.set_mode("object")
        elif k == Qt.Key.Key_B:
            self.bind()
        elif k == Qt.Key.Key_J:
            self.start_place()
        elif k == Qt.Key.Key_I:
            self.key()
        elif k in (Qt.Key.Key_R, Qt.Key.Key_G) and not e.modifiers() & Qt.KeyboardModifier.AltModifier:  # not the whole object
            if self.tool != "pose":
                self.set_tool("pose")
            if k == Qt.Key.Key_R:
                self.turn_bone()
            else:
                self.win.notice("A bone is posed by turning it: R, or drag it", 5000)
        elif k == Qt.Key.Key_R:
            self.clear("rotation")
        elif k == Qt.Key.Key_G:
            self.clear("location")
        elif k == Qt.Key.Key_P and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.parent()
        elif k == Qt.Key.Key_P:
            self.toggle_physical()
        elif k in (Qt.Key.Key_X, Qt.Key.Key_Delete):
            if self.bone and self.joint in (None, self.bone):
                self.remove_bone()
            else:
                self.remove()
        elif k == Qt.Key.Key_L:
            self.labels = not self.labels
            if self.overlay is not None:
                self.overlay.update()
        return True

    def _press(self, e) -> bool:
        pos = QPointF(e.position())
        if self.placing:
            self.place(pos)
            return True
        got = self.bone_press(e, pos)
        if got is not None:
            return got
        jid = self.joint_at(pos)
        if jid is None and self.tool == "pose":  # its tag names the joint: a click there picks it too
            jid = next((i for r, i in reversed(self.tag_joints) if r.contains(pos)), None)
        if jid is not None:
            self.joint = jid
            self.parts = []
            j = self.joint_spec(jid)
            row = self.row(jid)
            if j is not None and jid in self.info.get("free", []) and not isinstance(row.get("value"), list):
                v = float(row.get("value") or 0.0)
                self.drag = {"joint": jid, "press": pos, "start": v, "value": v, "now": pos, "kind": j["kind"]}
            self.refresh()
            return True
        part = self._pick(pos, "part")
        if part is None:
            return False  # empty space: the view orbits as usual
        if e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.parts = [x for x in self.parts if x != part] if part in self.parts else [*self.parts, part]
        else:
            self.parts = [part]
        self.joint = None
        self.refresh()
        return True

    def _move(self, e) -> bool:
        pos = QPointF(e.position())
        if self.bone_move(e, pos):
            return True
        if self.drag is not None:
            d = self.drag
            j = self.joint_spec(d["joint"])
            fine = 0.1 if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1.0
            d["value"] = d["start"] + fine * self._drag_delta(j, d["press"], pos)
            d["now"] = pos
            if self.overlay is not None:
                self.overlay.update()
            return True
        if self.placing:
            self._hover_place(pos)
            return False
        self.hover_weights(pos)
        hov = self.joint_at(pos)
        if hov != self.hover:
            self.hover = hov
            if self.overlay is not None:
                self.overlay.update()
        return False

    def _drag_delta(self, j: dict | None, a: QPointF, b: QPointF) -> float:
        """How far a needle drag from a to b moves the joint: the angle swept round a turning joint's centre on
        screen (degrees, signed by which way its axis faces), or the distance along a sliding joint's axis (m)."""
        gz = self.gizmo(j) if j else None
        if j is None or gz is None:
            return 0.0
        c = self._xy(gz["centre"][None])
        if not c:
            return 0.0
        c = c[0]
        if j["kind"] in S.ANGULAR and "axis" in gz:
            a0 = math.atan2(a.y() - c.y(), a.x() - c.x())
            a1 = math.atan2(b.y() - c.y(), b.x() - c.x())
            sweep = math.degrees((a1 - a0 + math.pi) % (2 * math.pi) - math.pi)
            # screen y points down: a turn that looks counter-clockwise is negative here; flip by the axis
            _, z = self._project(np.stack([gz["centre"], gz["centre"] + 1e-3 * gz["axis"]]))
            toward = z[1] < z[0]  # the axis points at the camera
            return -sweep if toward else sweep
        tip = self._xy((gz["centre"] + 1e-3 * gz["axis"])[None]) if "axis" in gz else None
        if not tip:
            return 0.0
        sx, sy = (tip[0].x() - c.x()) / 1e-3, (tip[0].y() - c.y()) / 1e-3  # screen px per metre along the axis
        n2 = sx * sx + sy * sy
        if n2 < 1e-9:
            return 0.0
        return ((b.x() - a.x()) * sx + (b.y() - a.y()) * sy) / n2

    def _release(self, e) -> bool:
        if self.bone_release(e, QPointF(e.position())):
            return True
        if self.drag is None:
            return False
        d, self.drag = self.drag, None
        if abs(d["value"] - d["start"]) > 1e-9:
            self.pose_value(d["joint"], d["value"])
        return True

    def selection_rect(self) -> QRectF | None:
        """Where the picked joint, bone or parts are on screen (the box keeps beside it)."""
        if self.bone and self.joint in (None, self.bone):
            ends = self.bone_ends(self.bone)
            pts = self._xy(np.stack(ends)) if ends else None
            if pts:
                return QRectF(pts[0], pts[1]).normalized().adjusted(-20, -20, 20, 20)
        if self.joint:
            j = self.joint_spec(self.joint)
            gz = self.gizmo(j) if j else None
            if gz is not None:
                c = self._xy(gz["centre"][None])
                if c:
                    return QRectF(c[0].x() - 30, c[0].y() - 30, 60, 60)
        return None

    def describe(self) -> dict[str, Any]:
        """What Rig mode shows (tests and the UI dump)."""
        return {"active": self.active, "rig": self.rig_node, "pose": self.pose_node, "joint": self.joint,
                "parts": list(self.parts), "placing": self.placing, "mode": self.info.get("mode"),
                "story": self.info.get("story"), "tool": self.tool, "bone": self.bone,
                "bones": len(self.bones()), "chains": {k: v["mode"] for k, v in self.chains().items()}}  # fmt: skip
