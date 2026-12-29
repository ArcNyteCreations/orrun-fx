# SPDX-License-Identifier: GPL-3.0-or-later
"""Village mode: pick a building of a village in the shot, move it, turn it, change it or take it out (docs/VILLAGES.md "In the shot").

The ground plan of every building is drawn over the shot. Dragging one pins it where it is dropped and the paths and the others arrange
round it. Every change is one ``building_change`` command: one undo step."""

from __future__ import annotations

import hashlib
import json
import threading

import numpy as np
from PySide6.QtCore import QPointF, QSignalBlocker, Qt
from PySide6.QtGui import QPainter, QPolygonF
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QGridLayout, QHBoxLayout, QLabel, QPushButton, QWidget

from ..village.style import COVERS
from .draw_modes import DrawMode, _Box, _fit
from .ui_results import UiResults
from .widgets import PropPanel
from .widgets import RealSpinBox

NOTE = "Village · click a building · drag to move it · [ ] turn · Delete take it out · Esc let go · Tab: Object"
NODES = ("village_people", "village_buildings", "village_layout", "village_build")
TURN = 15.0  # degrees for one press of [ or ]
AS_IT_COMES = "as it comes"


def upstream(graph: dict, node: str) -> list[str]:
    seen, todo = [], [node]
    while todo:
        k = todo.pop()
        if k not in seen:
            seen.append(k)
            todo += [ln["from"] for ln in graph.get("links", []) if ln["to"] == k]
    return sorted(seen)


class VillageMode(DrawMode):
    KIND = "village"
    NOTE = NOTE
    KEYS = frozenset({Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight, Qt.Key.Key_Delete, Qt.Key.Key_X, Qt.Key.Key_Escape})

    def __init__(self, win):
        super().__init__(win)
        self.results = UiResults(self, name="village-plan")
        self.node: str | None = None  # the Village Layout being worked on
        self.picked: str | None = None  # a building's name
        self.places: dict = {}  # name -> village.layout.Place
        self.left: list[str] = []  # what found no room
        self.error = ""
        self._turned: dict[tuple, float] = {}  # (layout, building) -> degrees sent while the worker is still on it
        self._key, self._busy, self._got = "", False, None

    # -- which village -------------------------------------------------------------------------------------------------
    def layouts(self) -> list[str]:
        g = self.engine.scene.graph or {}
        fed = {ln["to"] for ln in g.get("links", []) if ln["in"] == "buildings"}
        return [k for k, n in g.get("nodes", {}).items() if n["type"] == "village_layout" and k in fed]

    def layout_of(self, node: str) -> str | None:
        """The layout that a node of a village belongs to."""
        from ..core.commands import CommandError

        n = self.engine.scene.graph.get("nodes", {}).get(node)
        if n is None or n["type"] not in NODES:
            return None
        try:
            return self.engine._village_of(node)[2]
        except CommandError:  # half wired
            return None

    def enter(self) -> bool:
        have = self.layouts()
        if not have:
            self.win.notice("No village here: add one from the Library's Villages and buildings", 6000)
            return False
        picked = [at for k in self.win.node_view.selected_nodes() if (at := self.layout_of(k)) in have]
        if self.node not in have or picked:
            self.use((picked or have[-1:])[0])
        self.ask()
        return super().enter()

    def use(self, layout: str | None) -> None:
        if layout != self.node:
            self.node, self.picked, self.drag, self.places, self.left, self._key = layout, None, None, {}, [], ""

    def summary(self) -> str:
        return self.picked or f"{len(self.places)} buildings"

    def changes(self) -> dict:
        """What was changed by hand on the picked building."""
        g = self.engine.scene.graph
        src = next((ln["from"] for ln in g.get("links", []) if ln["to"] == self.node and ln["in"] == "buildings"), None)
        try:
            return json.loads(g["nodes"][src]["params"].get("changes") or "{}").get(self.picked, {}) if src else {}
        except json.JSONDecodeError:
            return {}

    # -- where everything stands ---------------------------------------------------------------------------------------
    def ask(self) -> None:
        """Lay it out again when it changed, away from the window's own thread."""
        if self._got is not None:
            key, places, left, error = self._got
            self._got = None
            if key == self._key:
                self.places, self.left, self.error = places, left, error
                if self.picked is not None and self.picked not in places:
                    self.picked = None
        g = self.engine.scene.graph
        if self._busy or self.node not in g.get("nodes", {}):
            return
        up = upstream(g, str(self.node))
        part = {"nodes": {k: {a: b for a, b in g["nodes"][k].items() if a != "pos"} for k in up}, "links": [ln for ln in g["links"] if ln["to"] in up]}
        text = json.dumps([part, self.node], sort_keys=True, default=str)
        key = hashlib.sha1(text.encode()).hexdigest()
        if key == self._key:
            return
        self._key, self._busy = key, True
        threading.Thread(target=self._run, args=(json.loads(text)[0], self.node, key), daemon=True, name="village-plan").start()

    def _run(self, g: dict, node: str, key: str) -> None:
        from ..core import nodegraph as G

        try:
            o = G.Graph(g).evaluate(node)["village"]
            self._got = (key, {p.need.name: p for p in o.places}, [n.name for n in o.left_out], "")
        except Exception as e:  # noqa: BLE001 - said over the shot; the node has the same badge
            self._got = (key, {}, [], str(e))
        finally:
            self._busy = False
        self.results.post(self._fresh)

    def _fresh(self) -> None:
        self.ask()
        if self.active:
            super().refresh()

    def wait(self, timeout: float = 60.0) -> None:
        import time

        end = time.monotonic() + timeout
        self.ask()
        while (self._busy or self._got is not None) and time.monotonic() < end:
            time.sleep(0.01)
            self.ask()

    # -- picking and moving --------------------------------------------------------------------------------------------
    def corners(self, name: str, moved=(0.0, 0.0)) -> np.ndarray:
        p = self.places[name]
        return np.column_stack([p.corners() + moved, np.full(4, p.z + 0.05)])

    def under(self, pos: QPointF) -> str | None:
        """The building whose plan, or the block that stands on it, is under a place in the shot; the nearest one."""
        best = (np.inf, None)
        for name, p in self.places.items():
            q = self.corners(name)
            high = p.design.tall()
            xy, z = self.project(np.vstack([q, q + [0, 0, high]]))
            if (z <= 0).any() or not np.isfinite(xy).all() or z.min() >= best[0]:
                continue
            lo, hi = xy.min(0), xy.max(0)
            if not (lo[0] <= pos.x() <= hi[0] and lo[1] <= pos.y() <= hi[1]):
                continue
            sides = [(0, 1, 2, 3), (4, 5, 6, 7), *((i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4) for i in range(4))]
            if any(QPolygonF([QPointF(*xy[i]) for i in s]).containsPoint(pos, Qt.FillRule.OddEvenFill) for s in sides):
                best = (float(z.min()), name)
        return best[1]

    def ground(self, pos: QPointF, z: float) -> np.ndarray | None:
        """Where the pointer meets the level the building stands on."""
        o, d = (np.asarray(v, float) for v in self.view._ray(pos))
        if d[2] > -1e-3:  # it looks along the ground or at the sky
            return None
        return (o + d * (z - o[2]) / d[2])[:2]

    def pick(self, name: str | None) -> None:
        self.picked = name if name in self.places else None
        self.refresh()

    def press(self, pos: QPointF) -> bool:
        self.ask()
        name = self.under(pos)
        self.pick(name)
        if name is None:
            return False
        at = self.ground(pos, self.places[name].z)
        if at is not None:
            self.drag = {"name": name, "from": at, "by": np.zeros(2), "start": QPointF(pos), "on": False}
        return True

    def move(self, pos: QPointF) -> bool:
        d = self.drag
        if d is None or d["name"] not in self.places:
            return False
        d["on"] = d["on"] or (pos - d["start"]).manhattanLength() > 5
        at = self.ground(pos, self.places[d["name"]].z)
        if at is not None:
            d["by"] = at - d["from"]
        return True

    def release(self, pos: QPointF) -> bool:
        self.move(pos)
        d, self.drag = self.drag, None
        if d is not None and d["on"] and d["name"] in self.places:
            p = self.places[d["name"]]
            self.send(at=[round(p.x + d["by"][0], 3), round(p.y + d["by"][1], 3)])
        return True

    # -- changing ------------------------------------------------------------------------------------------------------
    def send(self, **what) -> None:
        if self.picked is not None and self.node in self.engine.scene.graph.get("nodes", {}):
            if self.win.pending == 0:
                self._turned.clear()
            if "turn" in what:
                self._turned[(self.node, self.picked)] = float(what["turn"])
            elif "pinned" in what.get("settings", {}):  # put back
                self._turned.pop((self.node, self.picked), None)
            self.win.send_args("building_change", {"node": self.node, "building": self.picked, **what})

    def facing(self) -> float:
        """The way the picked building was last told to face, in degrees: the village is laid out again some time after
        that, and the next turn of a held key goes on from it."""
        if self.win.pending and (self.node, self.picked) in self._turned:
            return self._turned[(self.node, self.picked)]
        pinned = self.changes().get("pinned")
        return float(pinned[2]) if pinned else float(np.degrees(self.places[self.picked].turn))

    def turn(self, by: float) -> None:
        if self.picked is not None:
            self.send(turn=round((self.facing() + by + 180.0) % 360.0 - 180.0, 1))

    def set(self, key: str, value) -> None:
        self.send(settings={key: value})

    def remove(self) -> None:
        self.send(remove=True)

    def as_it_was(self) -> None:
        """Take back every change made by hand on the picked building."""
        if ch := self.changes():
            self.send(settings=dict.fromkeys(ch))

    def key(self, k, shift: bool) -> None:  # noqa: ARG002
        K = Qt.Key
        if k in (K.Key_BracketLeft, K.Key_BracketRight):
            self.turn(TURN if k == K.Key_BracketLeft else -TURN)
        elif k in (K.Key_Delete, K.Key_X):
            self.remove()
        elif self.drag is not None:
            self.drag = None
        else:
            self.pick(None)

    def refresh(self) -> None:
        if self.node not in self.engine.scene.graph.get("nodes", {}):  # deleted, or another scene
            self.use((self.layouts()[-1:] or [None])[0])
        self.ask()
        super().refresh()

    # -- what is seen --------------------------------------------------------------------------------------------------
    def paint(self, p: QPainter, w: int, h: int) -> None:
        super().paint(p, w, h)
        self.ask()
        over = self.under(self.hover) if self.hover is not None and self.drag is None else None
        for name in self.places:
            if name not in (self.picked, over):
                self.lines(p, *self.project(self.corners(name)), True, "text.hi", 0.35)
        for name in [n for n in {over, self.picked} if n is not None and n in self.places]:
            by = self.drag["by"] if self.drag is not None and self.drag["on"] and self.drag["name"] == name else (0.0, 0.0)
            xy, z = self.project(self.corners(name, by))
            self.lines(p, xy, z, True, "edit.select" if name == self.picked else "text.hi", 0.95)
            if (z > 0).all():
                self.label(p, name, QPointF(float(xy[:, 0].mean()), float(xy[:, 1].min()) - 24))
        if not self.places:
            self.label(p, self.error[:160] or "Finding every building's place", self.view.low_corner())


class VillageBox(_Box):
    """Village mode's page: the buildings by name, why the picked one is there, and what can be changed on it."""

    def __init__(self, viewport, mode: VillageMode, stage=None):
        super().__init__(viewport, stage, "stageVillageBox", 300)
        self.mode = mode
        self.title = self.text("size.md", bold=True)
        self.lay.addWidget(self.title)
        self.names = QComboBox()
        self.names.setEditable(True)
        self.names.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.names.setAccessibleName("Building")
        self.names.setToolTip("Every building of this village; type part of a name to find it")
        done = self.names.completer()
        if done is not None:
            done.setFilterMode(Qt.MatchFlag.MatchContains)
        self.names.activated.connect(lambda _i: mode.pick(self.names.currentText()))
        self.lay.addWidget(self.names)
        self.why = self.text()
        self.lay.addWidget(self.why)
        self.body = QWidget()
        grid = QGridLayout(self.body)
        grid.setContentsMargins(0, 0, 0, 0)
        self.boxes: dict[str, QDoubleSpinBox] = {}
        for i, (key, word, tip, lo, hi, step, dec) in enumerate((
            ("turn", "Turned", "Degrees; 0: its front looks along -Y  ([ and ])", -360.0, 360.0, 5.0, 1),
            ("age", "Age", "0 new to 1 a ruin; below 0: as old as the village around it", -0.05, 1.0, 0.05, 2),
            ("wide", "Wide", "Meters along its front", 1.0, 60.0, 0.5, 1),
            ("deep", "Deep", "Meters from front to back", 1.0, 60.0, 0.5, 1),
            ("storeys", "Storeys", "Floors above each other", 1.0, 12.0, 1.0, 0),
        )):  # fmt: skip
            s = RealSpinBox()
            s.setRange(lo, hi)
            s.setSingleStep(step)
            s.setDecimals(dec)
            if key == "age":
                s.setSpecialValueText("as the rest")
            s.setToolTip(tip)
            s.setAccessibleName(word)
            s.setKeyboardTracking(False)
            s.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
            s.valueChanged.connect(lambda v, k=key: self._typed(k, v))
            grid.addWidget(QLabel(word), i, 0)
            grid.addWidget(s, i, 1)
            self.boxes[key] = s
        self.cover = QComboBox()
        self.cover.addItems([AS_IT_COMES, *COVERS])
        self.cover.setAccessibleName("Roof Material")
        self.cover.textActivated.connect(lambda t: mode.set("cover", None if t == AS_IT_COMES else t))
        grid.addWidget(QLabel("Roof Material"), len(self.boxes), 0)
        grid.addWidget(self.cover, len(self.boxes), 1)
        self.lay.addWidget(self.body)
        row = QHBoxLayout()
        self.back = QPushButton("Restore")
        self.back.setToolTip("Takes back everything changed by hand on this building, its place too")
        self.back.clicked.connect(lambda _=False: mode.as_it_was())
        self.out = QPushButton("Remove")
        self.out.setToolTip("Leaves this building out of the village  (Delete)")
        self.out.clicked.connect(lambda _=False: mode.remove())
        row.addWidget(self.back)
        row.addWidget(self.out)
        self.lay.addLayout(row)
        self.hide()

    def _typed(self, key: str, v: float) -> None:
        if key == "turn":
            self.mode.send(turn=v)
        elif key == "age" and v < 0:
            self.mode.set(key, None)
        else:
            self.mode.set(key, int(v) if key == "storeys" else round(v, 3))

    def sync(self) -> None:
        m = self.mode
        if not m.active:
            self.hide()
            return
        self.title.setText(m.node or "Village")
        every = list(m.places)
        with QSignalBlocker(self.names):
            if [self.names.itemText(i) for i in range(self.names.count())] != every:
                self.names.clear()
                self.names.addItems(every)
            self.names.setCurrentIndex(every.index(m.picked) if m.picked in every else -1)
        p = m.places.get(m.picked)
        mine = m.changes() if p is not None else {}
        if p is None:
            self.why.setText("Click a building in the view, or pick one above." + (f" No room was found for: {', '.join(m.left[:8])}." if m.left else ""))
        else:
            self.why.setText(p.need.why + (". Changed by hand." if mine else "."))
            main = p.design.parts[0] if p.design.parts else None
            now = {"turn": (np.degrees(p.turn) + 180.0) % 360.0 - 180.0, "age": float(mine.get("age", -0.05)), "wide": main.x1 - main.x0 if main else 1.0, "deep": main.y1 - main.y0 if main else 1.0, "storeys": len(main.storeys) if main else 1}
            for k, s in self.boxes.items():
                with QSignalBlocker(s):
                    s.setValue(float(now[k]))
            for w in (self.boxes["wide"], self.boxes["deep"], self.boxes["storeys"], self.cover):
                w.setEnabled(main is not None)  # a tent, a tree or a mine has no walls to resize and no roof to cover
            with QSignalBlocker(self.cover):
                self.cover.setCurrentText(str(mine.get("cover") or AS_IT_COMES))
        self.body.setVisible(p is not None)
        self.back.setVisible(p is not None)
        self.out.setVisible(p is not None)
        self.back.setEnabled(bool(mine))
        self.show()
        _fit(self)


def lens(window, node: str) -> PropPanel | None:
    """The Lens's section on a village's nodes: the way into Village mode."""
    mode = window.village_mode
    at = mode.layout_of(node)
    if at is None:
        return None
    panel = PropPanel("Buildings")
    b = QPushButton("Edit Buildings")
    b.setObjectName("villageEdit")
    b.setToolTip("Village mode: pick, move, turn, change or take out single buildings")

    def go() -> None:
        mode.use(at)
        window.edit_mode.set_mode("village")

    b.clicked.connect(lambda _=False: go())
    panel.body_layout.addWidget(b)
    return panel
