# SPDX-License-Identifier: GPL-3.0-or-later
"""Parts mode: build a hard surface out of real parts (the Parts workspace; docs/plans/parts-tab.md).

The shape that is shown becomes the hull. On it:

- **Panel** (P): drag a box. Its sides line up with the panel beside it and snap to edges; the set gap opens by itself.
  Type a size while dragging: ``600 x 400``, Enter.
- **Split** (K): click a panel to cut it in two; drag to turn the cut (in steps of 15 degrees), R turns it square.
- **Bolt** (F): click. The bolt cuts its own hole through the panel and every rib behind it. Shift+click: all round a panel.
- **Rib** (R): drag a line; the rib goes behind the panels. **Hinge** (H): click the edge a panel turns on, then drag the
  panel to open it.
- **Fit check** (C): the measured gaps, and what is wrong with a button that puts it right. It runs after every change.
- **Pull off** (T): click a panel. **Ruler** (M): two points, or three for an angle.
- **Pull apart** (the slider): every part away from the others, and back. **Only this** (Numpad /): the picked parts alone.
- **Select** (S): click (Shift adds), drag a bolt, a rib or a panel's edge; X deletes.

Every edit is one command (parts_*), so a script and an agent do the same and one undo takes it back.
"""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, NamedTuple

import numpy as np
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QPainter, QPen

from ..assembly import edit as E
from ..assembly import spec as S
from ..assembly.build import Build, kept, on_hull, place
from ..assembly.commands import PARTS_COMMANDS, PARTS_READS
from ..assembly.nodes import assembly_of
from ..assembly.spec import AssemblyError
from ..assembly.view import spread
from ..core import scene_objects as SO
from .draw_modes import PICK_PX, DrawMode
from .sculpt_mode import col, hit
from .ui_results import UiResults

log = logging.getLogger(__name__)


class Tool(NamedTuple):
    word: str
    icon: str
    key: Qt.Key
    tip: str
    how: str  # what to do now, in the box


TOOLS = {
    "select": Tool("Select", "tool_select", Qt.Key.Key_S, "Click a part (Shift adds); drag a bolt, a rib or a panel's edge  (S)",
                   "Click a part. Drag a bolt, a rib or a panel's edge to move it; X deletes."),
    "panel": Tool("Panel", "parts_panel", Qt.Key.Key_P, "Drag a panel onto the base shape; type 600 x 400 for an exact size  (P)",
                  "Drag a box on the base shape. It snaps to the panels beside it and leaves the gap. Type 600 x 400 while dragging for an exact size."),
    "split": Tool("Split", "parts_split", Qt.Key.Key_K, "Cut a panel in two; the gap opens along the cut  (K)",
                  "Click a panel to cut it there. Drag to turn the cut, R turns it square."),
    "bolt": Tool("Bolt", "parts_bolt", Qt.Key.Key_F, "Click to bolt through a panel and what is behind it; Shift+click: all round  (F)",
                 "Click where a bolt goes: it cuts its hole through the panel and the ribs behind. Shift+click a panel to bolt it all round."),
    "rib": Tool("Rib", "parts_rib", Qt.Key.Key_R, "Drag a rib behind the panels  (R)",
                "Drag a line: the rib goes behind the panels there."),
    "hinge": Tool("Hinge", "parts_hinge", Qt.Key.Key_H, "Click the edge a panel turns on, then drag the panel open  (H)",
                  "Click the edge a panel turns on. Then drag that panel to open and shut it."),
    "check": Tool("Fit check", "parts_check", Qt.Key.Key_C, "Measure every gap, open every hinge and list what is wrong  (C)", ""),
    "pull": Tool("Pull off", "parts_pull", Qt.Key.Key_T, "Click a panel to pull it off; click its place to put it back  (T)",
                 "Click a panel to take it off with its bolts, and see what is behind it."),
    "ruler": Tool("Ruler", "parts_ruler", Qt.Key.Key_M, "Click two points to measure; a third gives the angle  (M)",
                  "Click two points. A third one gives the angle between."),
}
NOTE = ("Parts · P panel · K split · F bolt · R rib · H hinge · C fit check · T pull off · M ruler · S select · X delete · "
        "Tab: Object mode")  # fmt: skip
FITTING = 15.0  # degrees between the directions a cut or a panel snaps to
MAKING = ("panel", "split", "bolt", "rib", "hinge", "pull")  # tools that work on the parts where they belong
BACK = 0.004  # m: how far behind the deepest rib the hull is shown while parts are built on it
TYPED = re.compile(r"^\s*(\d*\.?\d+)\s*(?:[x,]\s*(\d*\.?\d+)?)?\s*$")


class PartsMode(DrawMode):
    """Parts mode's state, keys and clicks; MainWindow owns one (``win.parts_mode``)."""

    KIND = "parts"
    NOTE = NOTE
    KEYS = frozenset({*(t.key for t in TOOLS.values()), Qt.Key.Key_X, Qt.Key.Key_Delete, Qt.Key.Key_Escape, Qt.Key.Key_BracketLeft,
                      Qt.Key.Key_BracketRight, Qt.Key.Key_A})
    TYPING = frozenset({*(Qt.Key(k) for k in range(Qt.Key.Key_0, Qt.Key.Key_9 + 1)), Qt.Key.Key_Period, Qt.Key.Key_Comma, Qt.Key.Key_X,
                        Qt.Key.Key_Backspace, Qt.Key.Key_Return, Qt.Key.Key_Enter})

    def __init__(self, win):
        super().__init__(win)
        self.node: str | None = None  # the Hull Parts node
        self.source: str | None = None  # the hull, while it has no such node yet
        self.tool = "panel"
        self.picked: list[str] = []
        self.over: str | None = None  # the part under the mouse
        self.set: dict[str, Any] = {"t": 0.005, "lift": 0.0, "slope": 0.0, "length": 0.0, "corner": 0.012, "style": "round", "side": "in", "material": "steel", "edge": 0.0008,
                                    "size": "M6", "head": "countersunk", "sink": 0.0, "spacing": 0.085, "w": 0.05, "depth": 0.012,
                                    "limit": 110.0, "snap": True, "step": 0.0}  # what new parts get
        self.turn = 0.0  # degrees a new panel or a cut is turned
        self.apart = 0.0  # 0 to 1: how far the parts are pulled away from each other, in the view only
        self.alone: frozenset[str] = frozenset()  # the parts looked at on their own
        self._was: tuple | None = None  # the camera before that
        self._offsets: dict | None = None
        self._core_live: Any = None
        self.see_through = False
        self.typed = ""
        self.points: list[np.ndarray] = []  # the ruler's
        self.found: dict = {"gaps": [], "swings": {}, "findings": []}
        self.asked = self.answered = 0  # numbers of the checks sent off and come back
        self._todo: list[tuple[str, dict]] = []  # edits waiting for the Hull Parts node to be made
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="parts")
        self.results = UiResults(self, "parts")
        self._b: Build | None = None
        self._outlines: dict[tuple, np.ndarray] = {}
        self._core_of = ""
        self._shift = False

    # -- entering and leaving ----------------------------------------------------------------------------------------
    def enter(self) -> bool:
        n = self.shown()
        g = self.engine.scene.graph
        node = next((k for k in (n, *(SO.upstream(g, n) if n else ())) if self.ntype(k) == "field_parts"), None) if n else None
        if node is None and (n is None or self.engine.field(n, frame=float(self.win.slider.value())) is None):
            what = self.win.ops.label(n) + " is not a solid shape. " if n else ""
            self.win.refuse(f"{what}Parts lie on a base shape and take its curves: add one (Add > Shape) or click one, then open Parts",
                            lambda: not self.active and self.shown() == n)
            return False
        self.node, self.source = node, None if node else n
        self.picked, self.points, self.typed, self._b = [], [], "", None
        self.found, self._core_of = {"gaps": [], "swings": {}, "findings": []}, ""
        self.apart, self.alone, self._was = 0.0, frozenset(), None
        self.view.parts_look, self.view.hurried = self.look, lambda: self.drag is not None and bool(self.drag.get("moved"))
        self.view.unshadowed = lambda: self.apart > 0.0  # a part's shadow on another reads as a dark patch on it
        super().enter()
        self.recheck()
        if node is not None and node != n:  # a node after it is shown, which may move or repeat the parts: they are edited where they stand
            self.win.send_args("set_node_flag", {"node": node, "flag": "display", "on": True})
        return True

    def leave(self) -> None:
        super().leave()
        self._todo = []
        self.view.parts_look = self.view.parts_core = None
        self.view.hurried = self.view.unshadowed = lambda: False
        self.view.update()

    # -- the assembly as it is -----------------------------------------------------------------------------------------
    @property
    def build(self) -> Build | None:
        """What stands on the hull now; an empty assembly while there is no Hull Parts node."""
        if self._b is None:
            try:
                f = self.engine.field(self.node or self.source, frame=float(self.win.slider.value()))
                if f is not None:
                    self._b = assembly_of(f) if self.node else Build(f, S.empty())
            except Exception:  # noqa: BLE001 - the graph is being changed, or does not cook: its node says why
                self._b = None
        return self._b

    def data(self) -> dict:
        b = self.build
        return S.empty() if b is None else b.a

    def kind(self, key: str) -> str:
        return {"p": "panel", "b": "bolt", "r": "rib"}.get(key[:1], "")

    def part(self, key: str) -> dict | None:
        try:
            return S.find(self.data(), key)[1]
        except AssemblyError:
            return None

    def chosen(self, kind: str) -> list[str]:
        return [k for k in self.picked if self.kind(k) == kind]

    def summary(self) -> str:
        a = self.data()
        if len(self.picked) == 1:
            return S.label(a, self.picked[0])
        if self.picked:
            return f"{len(self.picked)} parts"
        counts = [(len(a["panels"]), "panel"), (len(a["bolts"]), "bolt"), (len(a["ribs"]), "rib")]
        return " · ".join(f"{n} {w}{'' if n == 1 else 's'}" for n, w in counts if n) or "nothing built yet"

    def refresh(self) -> None:
        self._b = None
        self._outlines, self._offsets = {}, None
        if self.alone and not self._there(self.alone):
            self.only(())
        self.picked = [k for k in self.picked if self.part(k) is not None]
        self._core()
        super().refresh()

    # -- editing -------------------------------------------------------------------------------------------------------
    def do(self, command: str, **args) -> None:
        """Send one edit; the first one puts the Hull Parts node on the hull."""
        if self.node is not None:
            self.win.send_args(command, {"node": self.node, **args})
            return
        if not self._todo:
            self.win.send_args("parts_add", {"node": self.source})
        self._todo.append((command, args))

    def on_done(self, name: str, result) -> None:
        if not self.active:
            return
        g = self.engine.scene.graph
        if name == "parts_add" and isinstance(result, dict):
            self.node = result["node"]
            todo, self._todo = self._todo, []
            for command, args in todo:
                self.do(command, **args)
        if self.node is None and name in ("undo", "redo"):
            self.node = next((lk["to"] for lk in g["links"] if lk["from"] == self.source and self.ntype(lk["to"]) == "field_parts"), None)
        if (self.node or self.source) not in g["nodes"]:
            if self.node is not None and self.source in g["nodes"]:  # its first edit was undone
                self.node = None
            else:
                self.win.edit_mode.set_mode("object")
                return
        if name in PARTS_READS:
            return
        if name in ("parts_panel", "parts_bolt", "parts_rib") and isinstance(result, dict):
            self.picked = [result["part"]] if name != "parts_bolt" else []
        self.refresh()
        if name != "parts_add":
            self.recheck()

    def on_failed(self, message: str) -> None:
        self._todo = []
        super().on_failed(message)

    def choose(self, tool: str) -> None:
        self.tool, self.drag, self.typed = tool, None, ""
        if tool in MAKING:
            self.together()
        self.points = []
        if tool == "check":
            self.recheck(swing=True)
        self.refresh()

    def pick(self, key: str | None, add: bool = False) -> None:
        if key is None:
            self.picked = self.picked if add else []
        elif add:
            self.picked = [k for k in self.picked if k != key] if key in self.picked else [*self.picked, key]
        else:
            self.picked = [key]
        self.refresh()

    def remove(self) -> None:
        if self.picked:
            self.do("parts_remove", parts=list(self.picked))

    def change(self, values: dict) -> None:
        """A setting of the picked parts, or of the next ones where none is picked."""
        kind = self.settings_for()
        keys = self.chosen(kind)
        self.set.update({k: v for k, v in values.items() if k in self.set})
        if keys:
            self.do("parts_set", parts=keys, values=values)
        else:
            self.refresh()

    def settings_for(self) -> str:
        """Which kind of part the box shows the settings of."""
        if self.picked:
            return self.kind(self.picked[-1])
        return {"panel": "panel", "bolt": "bolt", "rib": "rib"}.get(self.tool, "")

    # -- the fit check, beside the window -----------------------------------------------------------------------------------
    def recheck(self, swing: bool | None = None) -> None:
        from ..assembly import fit as F

        b = self.build
        if b is None or not b.a["panels"]:
            self.found = {"gaps": [], "swings": {}, "findings": []}
            self.answered = self.asked
            return
        self.asked += 1
        n, swing = self.asked, self.tool == "check" if swing is None else swing
        a = S.parse(S.dumps(b.a))

        def run() -> None:
            if n != self.asked:  # another change came meanwhile
                return
            try:
                got: Any = F.check(Build(b.hull, a), swing)
            except Exception as e:  # noqa: BLE001 - what the check can't measure is said, not hidden
                log.warning("fit check: %s", e, exc_info=not isinstance(e, AssemblyError))
                got = {"gaps": [], "swings": {}, "findings": [], "error": str(e)}
            self.results.post(self._checked, n, got)

        self._pool.submit(run)

    def shutdown(self) -> None:
        """The window closes: it doesn't wait for what is still being measured, and that lands nowhere."""
        self.asked += 1  # a check that has not begun has nothing to do
        self.results.close()
        self._pool.shutdown(wait=False, cancel_futures=True)

    def _checked(self, n: int, got) -> None:
        self.answered = max(self.answered, n)
        if n != self.asked or not self.active:
            return
        self.found = got
        super().refresh()

    def wait(self, timeout: float = 60.0) -> None:
        """Until the check that was asked for is in (tests)."""
        import time

        from PySide6.QtWidgets import QApplication

        end = time.monotonic() + timeout
        while self.answered < self.asked and time.monotonic() < end:
            QApplication.processEvents()
            time.sleep(0.005)

    def fix(self, finding: dict | None) -> None:
        self.do("parts_fix", **({} if finding is None else {"finding": finding}))

    # -- how the view shows it ---------------------------------------------------------------------------------------------
    def look(self, node: str, owner: str, kind: str, colour: tuple):
        """What the view does with a solid of the assembly ``node`` (``viewport._trace_parts``): its colour, and where it is
        moved to. None: not shown."""
        if node != self.node:
            return colour, None
        if self.see_through and kind in ("panel", "hinge", "leaf") or self.alone and owner not in self.alone:
            return None
        return colour, self.moved(owner, kind)

    def moved(self, owner: str, kind: str) -> np.ndarray | None:
        b = self.build
        if b is None or (not (self.apart and not self.alone) and not self._swinging()):
            return None
        M = np.eye(4)
        panel = b.held[owner]["panel"] if kind == "bolt" and owner in b.held else owner
        d = self.drag or {}
        if d.get("what") == "swing" and kind != "leaf" and panel in b.panels:
            h = b.panels[panel]["hinge"]
            if panel == d["part"] or h is not None and h["with"] == d["part"]:  # double doors open together
                M = b.swing(panel, min(d["now"], h["limit"])) @ np.linalg.inv(b.swing(panel))
        if self.apart and not self.alone:  # a part on its own is whole, its hinges on it
            if self._offsets is None:
                self._offsets = spread(b, self.apart)
            M = place(np.eye(3), self._offsets.get((owner, kind), np.zeros(3))) @ M
        return M

    def _swinging(self) -> bool:
        return (self.drag or {}).get("what") == "swing"

    def _there(self, keys) -> frozenset[str]:
        return frozenset(k for k in keys if self.part(k) is not None)

    def pull_apart(self, amount: float) -> None:
        """The exploded view: every part away from the others, 0 (together) to 1. The model stays as it is."""
        self.apart, self._offsets = float(np.clip(amount, 0.0, 1.0)), None
        if self.apart and self.tool in MAKING:
            self.tool, self.drag = "select", None
            super().refresh()
        self._show_core()
        self._redraw()

    def only(self, keys) -> None:
        """Look at these parts alone, close up; none: at all of them again, from where the view was."""
        cam = self.view.camera
        self.alone = self._there(keys)
        if self.alone:
            if self._was is None:
                self._was = (np.array(cam.target, float), cam.distance, cam.yaw, cam.pitch)
            pts = np.concatenate([self.outline(k) for k in sorted(self.alone)])
            lo, hi = pts.min(0), pts.max(0)
            cam.target = 0.5 * (lo + hi)
            cam.distance = max(0.5 * float(np.linalg.norm(hi - lo)), 0.012) / np.sin(0.5 * cam.angle) * 1.15
        elif self._was is not None:
            cam.target, cam.distance, cam.yaw, cam.pitch = self._was
            self._was = None
        self._show_core()
        super().refresh()
        self._redraw()

    def toggle_only(self) -> None:
        if self.alone:
            self.only(())
        elif self.picked:
            self.only(self.picked)
        else:
            self.win.notice("Click the part to look at first", 3000)

    def together(self) -> None:
        """Every part shown, in its place: where parts are made."""
        if self.alone:
            self.only(())
        if self.apart:
            self.pull_apart(0.0)

    def through(self, on: bool) -> None:
        self.see_through = bool(on)
        self._redraw()

    def _redraw(self) -> None:
        self.view.update()
        if self.overlay is not None:
            self.overlay.update()

    def _core(self) -> None:
        """The hull behind the parts: set back past the deepest rib, so that a gap shows what is really behind it."""
        b = self.build
        if not self.active or b is None or not (b.a["panels"] or b.a["ribs"]) or self.node != self.shown():
            self._core_live, self._core_of = None, ""
            self._show_core()
            return
        deep = max([p["t"] for p in b.a["panels"]], default=0.0) + max([r["depth"] for r in b.a["ribs"]], default=0.0) + BACK
        nodes = {**b.hull._nodes, "core": {"kind": "offset", "child": b.hull.root, "amount": -float(deep)}}
        f = kept("core", nodes, "core")
        key = f.key()
        if key == self._core_of:
            return
        self._core_of, node = key, self.node

        def run() -> None:
            from .field_store import QUICK_CELLS, LiveField, bake, pack

            try:
                st = bake(f, QUICK_CELLS, False)
                live = None if st is None else LiveField(str(node), f, st, pack(st), True)
            except Exception as e:  # noqa: BLE001 - a hull thinner than the parts has no inside to show
                log.info("no hull behind the parts: %s", e)
                live = None
            self.results.post(self._cored, key, live)

        self._pool.submit(run)

    def _cored(self, key: str, live) -> None:
        if self.active and key == self._core_of:
            self._core_live = live
            self._show_core()
            self._redraw()

    def _show_core(self) -> None:
        self.view.parts_core = None if self.apart or self.alone else self._core_live

    # -- where the mouse is -------------------------------------------------------------------------------------------------
    def hull_at(self, pos: QPointF) -> np.ndarray | None:
        b = self.build
        if b is None:
            return None
        o, d = (np.asarray(v, float) for v in self.view._ray(pos))
        try:
            return hit(b.hull, o, d)
        except Exception:  # noqa: BLE001 - a hull mid-edit
            return None

    def part_at(self, pos: QPointF) -> tuple[str, str, np.ndarray] | None:
        """(part, kind of solid, point) under the mouse, as the view shows it."""
        from .field_store import part_hit

        live = self.view.traced_field()
        if live is None or not live.pieces or live.node != self.node:
            return None
        o, d = (np.asarray(v, float) for v in self.view._ray(pos))
        eye = np.eye(4)
        there = {k["id"] for k in (*self.data()["panels"], *self.data()["bolts"], *self.data()["ribs"])}
        skip = {w for part in live.pieces for w in part.owners if w not in there or (self.see_through and part.kind == "panel")
                or (self.alone and w not in self.alone)}

        def moved(owner, kind):
            M = self.moved(owner, kind)
            return eye if M is None else M

        got = part_hit(live, o, d, skip, moved)
        return None if got is None else (got[1], got[2], o + got[0] * d)

    def panel_at(self, pos: QPointF) -> str | None:
        """The panel whose place on the hull is under the mouse, also one that is off or open."""
        b, x = self.build, self.hull_at(pos)
        if b is None or x is None:
            return None
        inside = [(float(b.regions[k].depth(x[None])[0]), k) for k in b.panels]
        best = max(inside, default=(-1.0, ""))
        return best[1] if best[0] > -0.5 * b.a["gap"] else None

    def _edge_at(self, pos: QPointF) -> tuple[str, int] | None:
        """The panel edge under the mouse."""
        b, x = self.build, self.hull_at(pos)
        if b is None or x is None or not b.panels:
            return None
        got = E.nearest_edge(b, x)
        if got is None:
            return None
        xy, z = self.project(self.edge_line(got[0], got[1]))
        if (z <= 0).any():
            return None
        d = _to_line(np.array([pos.x(), pos.y()]), xy)
        return (got[0], got[1]) if d <= PICK_PX else None

    def _reach(self) -> float:
        return E.SNAP if self.set["snap"] else 0.0

    # -- the mouse -------------------------------------------------------------------------------------------------------------
    def eventFilter(self, obj, e) -> bool:
        if self.active and obj is self.view and e.type() == QEvent.Type.MouseButtonPress:
            self._shift = bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        try:
            return super().eventFilter(obj, e)
        except AssemblyError as err:  # a hull with no clear outside where the mouse is; an error left to Qt here goes round every other filter
            self.drag = None
            self.win.notice(f"Can't work there: {err}", 3000)
            return True

    def press(self, pos: QPointF) -> bool:
        self.view.setFocus()
        if self.build is None:
            return True
        if self.drag is not None:  # the second click of click, click
            return self._finish(pos)
        getattr(self, f"_press_{self.tool}")(pos, self._shift)
        self._redraw()
        return True

    def _press_select(self, pos, add) -> None:
        edge, got = None if self.apart or self.alone else self._edge_at(pos), self.part_at(pos)
        if got is not None and got[1] == "bolt":
            edge = None
        key = edge[0] if edge is not None else None if got is None else got[0]
        self.pick(key, add)
        if key is None or add or self.apart or self.alone:  # looked at, not moved
            return
        kind = self.kind(key)
        p = self.part(key)
        if p is None or (kind == "panel" and edge is None):
            if kind == "panel" and p is not None and p["hinge"] is not None:
                self._start_swing(pos, key)
            return
        self.drag = {"what": "move", "part": key, "edge": None if edge is None or kind != "panel" else edge[1], "press": pos, "at": self.hull_at(pos)}

    def _press_panel(self, pos, _add) -> None:
        x = self.hull_at(pos)
        b = self.build
        if x is None or b is None:
            self.pick(None)
            return
        fr = E.frame(b, x, turn=self.turn)
        self.drag = {"what": "panel", "press": pos, "frame": fr, "start": E.snap(b, fr, x, self._reach(), self.set["step"])}
        self.typed = ""

    def _press_rib(self, pos, _add) -> None:
        x, b = self.hull_at(pos), self.build
        if x is None or b is None:
            return
        fr = E.frame(b, x)
        self.drag = {"what": "rib", "press": pos, "frame": fr, "start": E.snap(b, fr, x, self._reach(), self.set["step"], ribs=False)}
        self.typed = ""

    def _press_split(self, pos, _add) -> None:
        key = self.panel_at(pos)
        if key is None:
            self.win.notice("Click the panel to cut in two", 3000)
            return
        self.drag = {"what": "split", "press": pos, "part": key, "at": self.hull_at(pos)}

    def _press_bolt(self, pos, add) -> None:
        b, x = self.build, self.hull_at(pos)
        if b is None or x is None:
            return
        kind = {"size": self.set["size"], "head": self.set["head"], "sink": self.set["sink"], "length": self.set["length"]}
        if add:
            key = self.panel_at(pos)
            if key is not None:
                self.ring(key)
            return
        self.do("parts_bolt", at=self._bolt_spot(b, x).tolist(), **kind)

    def ring(self, key: str, edges: list | None = None) -> None:
        self.do("parts_bolt_ring", part=key, spacing=self.set["spacing"], edges=edges, size=self.set["size"], head=self.set["head"], sink=self.set["sink"])

    def _bolt_spot(self, b: Build, x: np.ndarray) -> np.ndarray:
        """Where a bolt goes: on the middle of the rib there, and level with its neighbours."""
        if not self.set["snap"]:
            return x
        fr = E.frame(b, x)
        planes = []
        for k, r in b.ribs.items():
            g = b.regions[k]
            if g.depth(x[None])[0] > 0:
                planes.append((g.m[0], np.asarray(r["a"], float)))
        if len(planes) > 1 and abs(planes[0][0] @ planes[1][0]) > 0.7:
            planes = planes[:1]
        got = E.onto(b.hull, x, planes[:2]) if planes else x
        if len(planes) == 1:  # level with a bolt beside it
            for h in b.held.values():
                for way in (fr.x, fr.y):
                    if abs(way @ planes[0][0]) < 0.3 and abs((h["at"] - got) @ way) < 0.006:
                        return E.onto(b.hull, got, [planes[0], (way, h["at"])])
        return got

    def _press_hinge(self, pos, _add) -> None:
        got = self.part_at(pos)
        if got is not None and self.kind(got[0]) == "panel" and (self.part(got[0]) or {}).get("hinge"):
            self.pick(got[0])
            self._start_swing(pos, got[0])
            return
        edge = self._edge_at(pos) or self._near_edge(pos)
        if edge is None:
            self.win.notice("Click near the edge a panel turns on", 3000)
            return
        self.picked = [edge[0]]
        self.do("parts_hinge", part=edge[0], edge=edge[1], limit=self.set["limit"])

    def _near_edge(self, pos: QPointF) -> tuple[str, int] | None:
        """The nearest edge of the panel under the mouse."""
        key, b, x = self.panel_at(pos), self.build, self.hull_at(pos)
        got = None if key is None or b is None or x is None else E.nearest_edge(b, x, [key])
        return None if got is None else (got[0], got[1])

    def _start_swing(self, pos, key) -> None:
        p = self.part(key)
        if p is not None:
            self.drag = {"what": "swing", "part": key, "press": pos, "was": float(p["open"]), "now": float(p["open"])}

    def _press_check(self, pos, add) -> None:
        got = self.part_at(pos)
        self.pick(None if got is None else got[0], add)

    def _press_pull(self, pos, _add) -> None:
        got = self.part_at(pos)
        key = got[0] if got is not None and self.kind(got[0]) == "panel" else self.panel_at(pos)
        p = None if key is None else self.part(key)
        if key is None or p is None:
            self.win.notice("Click the panel to pull off", 3000)
            return
        self.picked = [key]
        self.do("parts_set", parts=[key], values={"off": not p["off"]})

    def _press_ruler(self, pos, _add) -> None:
        got, b = self.part_at(pos), self.build
        x = got[2] if got is not None else self.hull_at(pos)
        if x is None or b is None:
            return
        if len(self.points) >= 3:
            self.points = []
        self.points.append(self._ruler_snap(b, x))
        self.refresh()

    def _ruler_snap(self, b: Build, x: np.ndarray) -> np.ndarray:
        """Onto a corner, an edge's middle, a bolt or an edge that is near."""
        if not self.set["snap"]:
            return x
        spots = [h["at"] for h in b.held.values()]
        for p in b.panels.values():
            c = np.asarray(p["corners"], float)
            spots += [*c, *on_hull(b.hull, 0.5 * (c + np.roll(c, -1, 0)))]
        if spots:
            i = self.nearest(QPointF(*self.project(x)[0][0]), np.array(spots))
            if i is not None:
                return np.asarray(spots[i], float)
        near = E.nearest_edge(b, x, within=0.01) if b.panels else None
        return x if near is None else E.onto(b.hull, x, [E.plane(b, near[0], near[1])])

    def move(self, pos: QPointF) -> bool:
        d = self.drag
        if d is None:
            return False
        d["moved"] = True
        if d["what"] == "swing":
            d["now"] = self._angle(pos)
            self.view.update()
        return True

    def _angle(self, pos: QPointF) -> float:
        """Degrees a panel is open while it is dragged: as far as the mouse carries its far edge on the screen."""
        d, b = self.drag, self.build
        assert d is not None and b is not None
        key, limit = d["part"], b.panels[d["part"]]["hinge"]["limit"]
        far = b.regions[key].centre + (b.regions[key].centre - b.axis(key, b.panels[key]["hinge"]["edge"])[0])
        ways = np.linspace(0.0, limit, 56)
        if "path" not in d:  # where that edge goes, the same all through the drag
            d["path"] = np.array([(b.swing(key, float(w)) @ [*far, 1.0])[:3] for w in ways])
        pts = d["path"]
        xy, z = self.project(pts)
        was = np.array([np.interp(d["was"], ways, xy[:, k]) for k in (0, 1)])
        want = was + [pos.x() - d["press"].x(), pos.y() - d["press"].y()]
        off = np.hypot(*(xy - want).T) + 1e9 * (z <= 0)
        out = float(ways[int(np.argmin(off))])
        return 0.0 if out < 2.5 else out

    def release(self, pos: QPointF) -> bool:
        d = self.drag
        if d is None:
            return False
        if abs(pos.x() - d["press"].x()) + abs(pos.y() - d["press"].y()) < 5 and d["what"] in ("panel", "rib"):
            return True  # a click: the next click ends it
        return self._finish(pos)

    def _finish(self, pos: QPointF) -> bool:
        d, b = self.drag, self.build
        self.drag = None
        self.view.update()
        if d is None or b is None:
            return True
        still = abs(pos.x() - d["press"].x()) + abs(pos.y() - d["press"].y()) < 5
        what = d["what"]
        try:
            if what == "panel":
                end = self._end(b, d, pos)
                if end is not None:
                    corners = E.rectangle(b, d["frame"], d["start"], end)
                    self.do("parts_panel", corners=corners.tolist(), settings={k: self.set[k] for k in ("t", "corner", "style", "side", "slope", "lift", "material", "edge")})
            elif what == "rib":
                end = self._end(b, d, pos)
                if end is not None and np.linalg.norm(end.at - d["start"].at) > 0.01:
                    self.do("parts_rib", start=d["start"].at.tolist(), end=end.at.tolist(), settings={k: self.set[k] for k in ("w", "depth", "material")})
            elif what == "split":
                at, way = self._cut(b, d, pos)
                self.do("parts_split", part=d["part"], at=at.tolist(), way=way.tolist())
            elif what == "swing" and abs(d["now"] - d["was"]) > 0.05:
                self.do("parts_open", part=d["part"], angle=round(d["now"], 1))
            elif what == "move" and not still:
                x = self._to(b, d, pos)
                if x is not None:
                    self.do("parts_move", part=d["part"], to=x.tolist(), **({} if d["edge"] is None else {"edge": d["edge"]}))
        except AssemblyError as e:
            self.win.notice(str(e), 5000)
        self.typed = ""
        self.refresh()
        return True

    def _size(self) -> tuple[float | None, float | None]:
        m = TYPED.match(self.typed)
        if m is None:
            return None, None
        w, h = (None if v is None else 0.001 * float(v) for v in m.groups())
        return w, h

    def _end(self, b: Build, d: dict, pos: QPointF):
        """Where the box or line being drawn ends: under the mouse and snapped, or the size that was typed."""
        x = self.hull_at(pos)
        if x is None:
            return None
        fr, st = d["frame"], d["start"]
        end = E.snap(b, fr, x, self._reach(), self.set["step"], ribs=d["what"] == "panel")
        w, h = self._size()
        if w is None:
            return end
        if d["what"] == "rib":
            way = end.at - st.at
            return E.Snapped(E.on_hull(b.hull, st.at + w * way / max(np.linalg.norm(way), 1e-9))[0])
        u, v = (x - st.at) @ fr.x, (x - st.at) @ fr.y
        out = end
        far = [w, h]  # along the flat drawing plane; on a curved hull a side comes out longer, so they are corrected
        for _ in range(8):
            to = [st.at + np.copysign(far[0], u) * fr.x, None if h is None else st.at + np.copysign(far[1], v) * fr.y]
            planes = [(fr.x, to[0])] + ([(fr.y, to[1])] if to[1] is not None else [q for q in end.planes if abs(q[0] @ fr.y) > abs(q[0] @ fr.x)])
            away = x + ((to[0] - x) @ fr.x) * fr.x + (0.0 if to[1] is None else ((to[1] - x) @ fr.y)) * fr.y
            out = E.Snapped(E.onto(b.hull, E.drop(b.hull, away, fr.n)[0], planes), planes, ["typed"])
            c = E.rectangle(b, fr, st, out)
            sides = [np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[1])]
            if abs((c[1] - c[0]) @ fr.x) < abs((c[1] - c[0]) @ fr.y):
                sides.reverse()
            off = [abs(got - want) for got, want in zip(sides, (w, h), strict=True) if want is not None]
            if max(off) < 1e-6:
                break
            far = [None if want is None or f is None else f * want / got for f, want, got in zip(far, (w, h), sides, strict=True)]
        return out

    def _cut(self, b: Build, d: dict, pos: QPointF) -> tuple[np.ndarray, np.ndarray]:
        """(point, direction) of a cut: across the panel, or along the drag in steps of 15 degrees."""
        at = d["at"]
        pts = np.asarray(b.panels[d["part"]]["corners"], float)
        fr = E.frame(b, at, pts[1] - pts[0])
        near = E.nearest_edge(b, at, [d["part"]])
        if near is None:
            return at, fr.x
        got = E.snap(b, fr, at, 0.4 * self._reach(), self.set["step"])
        way = pts[(near[1] + 1) % len(pts)] - pts[near[1]]
        base = np.degrees(np.arctan2(way @ fr.y, way @ fr.x)) + 90.0 + self.turn  # square to the edge it starts at
        x = self.hull_at(pos)
        if x is not None and np.hypot(pos.x() - d["press"].x(), pos.y() - d["press"].y()) > 12:
            v = x - at
            base = np.degrees(np.arctan2(v @ fr.y, v @ fr.x))
            if self.set["snap"]:
                base = FITTING * round(base / FITTING)
        c, s = np.cos(np.radians(base)), np.sin(np.radians(base))
        return got.at, c * fr.x + s * fr.y

    def _to(self, b: Build, d: dict, pos: QPointF) -> np.ndarray | None:
        x = self.hull_at(pos)
        if x is None:
            return None
        kind = self.kind(d["part"])
        if kind == "bolt":
            return self._bolt_spot(b, x)
        if kind == "rib" and d["at"] is not None:
            r = b.ribs[d["part"]]
            x = 0.5 * (np.asarray(r["a"]) + np.asarray(r["b"])) + x - d["at"]
        fr = E.frame(b, x)
        return E.snap(b, fr, x, self._reach(), self.set["step"], but=d["part"], ribs=kind != "rib").at

    # -- the keys ----------------------------------------------------------------------------------------------------------------
    def _drawing(self) -> bool:
        return (self.drag or {}).get("what") in ("panel", "rib")

    def _ours(self, e) -> bool:
        plain = not e.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier)
        if plain and self._drawing() and e.key() in self.TYPING:
            return True
        return super()._ours(e)

    def key(self, k, shift: bool) -> None:
        if self._drawing() and k in self.TYPING:
            self._type(k)
        elif k == Qt.Key.Key_Escape:
            if self.drag is not None:
                self.drag, self.typed = None, ""
            elif self.points:
                self.points = []
            elif self.picked:
                self.pick(None)
            else:
                self.choose("select")
            self._redraw()
        elif k in (Qt.Key.Key_X, Qt.Key.Key_Delete):
            self.remove()
        elif k == Qt.Key.Key_A:
            a = self.data()
            self.picked = [] if self.picked else [x["id"] for kind in ("panels", "bolts", "ribs") for x in a[kind]]
            self.refresh()
        elif k in (Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight):
            self.turn = (self.turn + (FITTING if k == Qt.Key.Key_BracketRight else -FITTING)) % 180.0
            self.refresh()
        elif k == Qt.Key.Key_R and self.tool == "split":
            self.turn = (self.turn + 90.0) % 180.0
            self.refresh()
        else:
            self.choose(next(n for n, t in TOOLS.items() if t.key == k))

    def _type(self, k) -> None:
        if k in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if self.hover is not None:
                self._finish(self.hover)
        elif k == Qt.Key.Key_Backspace:
            self.typed = self.typed[:-1]
        else:
            self.typed += {Qt.Key.Key_Period: ".", Qt.Key.Key_Comma: " x ", Qt.Key.Key_X: " x "}.get(k) or chr(int(k))
        self._redraw()

    # -- drawing over the view -----------------------------------------------------------------------------------------------------
    def edge_line(self, key: str, edge: int) -> np.ndarray:
        """One edge of a panel as a line on the hull."""
        got = self._outlines.get((key, edge))
        b = self.build
        if got is None and b is not None:
            pts = np.asarray(b.panels[key]["corners"], float)
            a, c = pts[edge], pts[(edge + 1) % len(pts)]
            got = self._outlines[key, edge] = on_hull(b.hull, a + np.linspace(0, 1, 9)[:, None] * (c - a))
        return np.zeros((0, 3)) if got is None else got

    def outline(self, key: str) -> np.ndarray:
        """A part's outline as the view shows it."""
        b = self.build
        if b is None:
            return np.zeros((0, 3))
        kind = self.kind(key)
        if kind == "panel":
            pts = np.concatenate([self.edge_line(key, i)[:-1] for i in range(len(b.panels[key]["corners"]))])
            M = b.swing(key)
        elif kind == "rib":
            r, g = b.ribs[key], b.regions[key]
            side = 0.5 * r["w"] * g.m[0]
            a, c = np.asarray(r["a"], float), np.asarray(r["b"], float)
            pts, M = np.array([a - side, c - side, c + side, a + side]), np.eye(4)
        else:
            h = b.held[key]
            t = np.linspace(0, 2 * np.pi, 17)[:-1]
            from ..assembly.build import turn_to

            R = turn_to(h["n"])
            rad = 0.0005 * S.SIZES[self.data_of(key)["size"]].sunk[0]
            pts = h["at"] + rad * (np.cos(t)[:, None] * R[:, 0] + np.sin(t)[:, None] * R[:, 1])
            M = b.swing(h["panel"]) if h["panel"] else np.eye(4)
        N = self.moved(key, kind)
        M = M if N is None else N @ M
        return pts @ M[:3, :3].T + M[:3, 3]

    def data_of(self, key: str) -> dict:
        return S.find(self.data(), key)[1]

    def _loop(self, p: QPainter, pts, key: str, alpha: float = 0.95, closed: bool = True) -> None:
        if len(pts):
            self.lines(p, *self.project(pts), closed, key, alpha)

    def _say(self, p: QPainter, x, text: str, dx: float = 10.0, dy: float = -8.0) -> None:
        xy, z = self.project(x)
        if z[0] > 0:
            self.label(p, text, QPointF(xy[0, 0] + dx, xy[0, 1] + dy))

    def paint(self, p: QPainter, w: int, h: int) -> None:
        super().paint(p, w, h)
        b = self.build
        if b is None:
            return
        for k in self.picked:
            if self.part(k) is not None:
                self._loop(p, self.outline(k), "edit.select")
        if not self.apart and not self.alone:  # the marks stand where the parts belong
            self._paint_found(p, b)
        self._paint_ruler(p)
        try:
            if self.drag is not None and self.hover is not None:
                self._paint_drag(p, b, self.drag, self.hover)
            elif self.hover is not None and self.view.underMouse():
                self._paint_hover(p, b, self.hover)
        except AssemblyError as e:  # what is being drawn can't be made: the reason stands at the mouse
            if self.hover is not None:
                self.label(p, str(e), self.hover + QPointF(14, 14))

    def _paint_hover(self, p: QPainter, b: Build, pos: QPointF) -> None:
        if self.tool in ("select", "hinge"):
            edge = None if self.apart or self.alone else self._edge_at(pos) or (self._near_edge(pos) if self.tool == "hinge" else None)
            if edge is not None:
                self._loop(p, self.edge_line(*edge), "edit.select", 0.95, closed=False)
            elif self.tool == "select" and (got := self.part_at(pos)) is not None and self.part(got[0]) is not None:
                self._loop(p, self.outline(got[0]), "text.hi", 0.6)
        elif self.tool in ("panel", "rib"):
            x = self.hull_at(pos)
            if x is not None:
                got = E.snap(b, E.frame(b, x, turn=self.turn), x, self._reach(), self.set["step"], ribs=self.tool == "panel")
                self.dot(p, QPointF(*self.project(got.at)[0][0]), False, 3.0)
                if any(got.why):
                    self.label(p, ", ".join(t for t in got.why if t), pos + QPointF(14, 14))
        elif self.tool == "split":
            key, x = self.panel_at(pos), self.hull_at(pos)
            if key is not None and x is not None:
                self._paint_cut(p, b, key, *self._cut(b, {"part": key, "at": x, "press": pos}, pos))
        elif self.tool == "bolt":
            x = self.hull_at(pos)
            if x is not None:
                at = self._bolt_spot(b, x)
                holds = [S.label(b.a, k) for k in (*b.panels, *b.ribs) if b.regions[k].depth(at[None])[0] > 0]
                self.dot(p, QPointF(*self.project(at)[0][0]), bool(holds), 5.0)
                self.label(p, f"{self.set['size']} through {' and '.join(holds)}" if holds else "Nothing here to bolt", pos + QPointF(14, 14))
        elif self.tool == "pull" and (key := self.panel_at(pos)) is not None:
            self._loop(p, self.outline(key), "text.hi", 0.8)

    def _paint_cut(self, p: QPainter, b: Build, key: str, at, way) -> None:
        g = b.regions[key]
        far = float(np.linalg.norm(g.half[:2])) * 2.0
        pts = on_hull(b.hull, at + np.linspace(-far, far, 121)[:, None] * way)
        pts = pts[g.depth(pts) > -1e-4]
        self._loop(p, pts, "edit.select", 0.95, closed=False)
        if len(pts) > 1:
            for side in (pts[0], pts[-1]):
                self._say(p, 0.5 * (side + at), mm(np.linalg.norm(side - at)))

    def _paint_drag(self, p: QPainter, b: Build, d: dict, pos: QPointF) -> None:
        what = d["what"]
        if what == "panel":
            end = self._end(b, d, pos)
            if end is None:
                return
            c = E.rectangle(b, d["frame"], d["start"], end)
            line = np.concatenate([on_hull(b.hull, c[i] + np.linspace(0, 1, 9)[:-1, None] * (c[(i + 1) % 4] - c[i])) for i in range(4)])
            self._loop(p, line, "edit.select")
            for i in (0, 1):
                self._say(p, 0.5 * (c[i] + c[i + 1]), mm(np.linalg.norm(c[i + 1] - c[i])))
            words = self.typed + " mm" if self.typed else ", ".join(dict.fromkeys(t for t in end.why if t))
            if words:
                self.label(p, words, pos + QPointF(14, 14))
        elif what == "rib":
            end = self._end(b, d, pos)
            if end is not None:
                a = d["start"].at
                self._loop(p, on_hull(b.hull, a + np.linspace(0, 1, 17)[:, None] * (end.at - a)), "edit.select", closed=False)
                self.label(p, f"{self.typed} mm" if self.typed else mm(np.linalg.norm(end.at - a)), pos + QPointF(14, 14))
        elif what == "split":
            self._paint_cut(p, b, d["part"], *self._cut(b, d, pos))
        elif what == "swing":
            self.label(p, f"{d['now']:.0f}°", pos + QPointF(14, 14))
        elif what == "move":
            x = self._to(b, d, pos)
            if x is None:
                return
            if d["edge"] is None:
                self.dot(p, QPointF(*self.project(x)[0][0]), True, 6.0)
            else:
                line = self.edge_line(d["part"], d["edge"])
                m, at = E.plane(b, d["part"], d["edge"])
                by = float((x - at) @ m)
                self._loop(p, on_hull(b.hull, line + by * m), "edit.select", closed=False)
                self.label(p, mm(by, sign=True), pos + QPointF(14, 14))

    def _paint_found(self, p: QPainter, b: Build) -> None:
        if self.tool == "check":
            for g in self.found["gaps"]:
                if g["ok"]:
                    self._say(p, g["at"], f"✓ {1000 * g['gap']:.1f} mm")
        for i, f in enumerate(self.found["findings"]):
            xy, z = self.project(f["at"])
            if z[0] <= 0:
                continue
            c = QPointF(*xy[0])
            p.setPen(QPen(col("edit.keyline", 0.9), 5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(c, 9, 9)
            p.setPen(QPen(col("state.warning"), 2.2))
            p.drawEllipse(c, 9, 9)
            if self.tool == "check":
                self.label(p, str(i + 1), c + QPointF(10, -20))

    def _paint_ruler(self, p: QPainter) -> None:
        if self.tool != "ruler" or not self.points:
            return
        pts = np.array(self.points)
        if len(pts) > 1:
            self._loop(p, pts, "text.hi", closed=False)
        for x in pts:
            self.dot(p, QPointF(*self.project(x)[0][0]), True, 3.0)
        for a, c in zip(pts, pts[1:], strict=False):
            self._say(p, 0.5 * (a + c), mm(np.linalg.norm(c - a)))
        if len(pts) == 3 and (got := self.measured()) is not None:
            self._say(p, pts[1], f"{got['angle']:.1f}°", 12, 10)

    def measured(self) -> dict | None:
        """What the ruler reads now."""
        if len(self.points) < 2:
            return None
        return E.ruler(self.build, *self.points)


def mm(x: float, sign: bool = False) -> str:
    v = 1000.0 * float(x)
    return f"{v:+.1f} mm" if sign else f"{v:.0f} mm" if v >= 100 else f"{v:.1f} mm"


def _to_line(q: np.ndarray, xy: np.ndarray) -> float:
    a, b = xy[:-1], xy[1:]
    t = np.clip(((q - a) * (b - a)).sum(1) / np.maximum(((b - a) ** 2).sum(1), 1e-9), 0, 1)
    return float(np.min(np.linalg.norm(q - a - t[:, None] * (b - a), axis=1)))


__all__ = ["PARTS_COMMANDS", "TOOLS", "PartsMode", "Tool", "mm"]
