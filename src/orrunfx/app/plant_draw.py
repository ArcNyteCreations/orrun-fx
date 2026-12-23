# SPDX-License-Identifier: GPL-3.0-or-later
"""Plant mode: branches drawn onto one tree and trimmed off it, in the shot (docs/PLANTS.md "By hand").

A branch starts at the wood nearest to where the pen goes down and is drawn at that depth, facing the camera. The trimmer is a ball
that takes away what it passes over. Every stroke is one ``plant_shape`` command: one undo step."""

from __future__ import annotations

import hashlib
import json
import threading

import numpy as np
from PySide6.QtCore import QPointF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton, QToolButton

from ..core.plant_commands import plant_chain
from .draw_modes import DrawMode, _Box, _fit, _place_right
from .sculpt_mode import col

PLANT_NOTE = "Plant · B branch · T trim · [ ] size of the trimmer · Esc drop the stroke · Tab: Object"
SWAYS = ("plant_wind", "plant_react")  # they bend a plant and leave its foot where it is
NEAR = {"branch": 40.0, "trim": 90.0}  # pixels from wood within which a stroke starts


def affine(graph: dict, node: str, frame: float = 0.0) -> np.ndarray:
    """(4, 3): where the plant's own (0, 0, 0) and the ends of its axes stand in the scene, through the moves wired after it."""
    from ..core import nodegraph as G
    from ..core.geometry import Geometry

    P = np.vstack([np.zeros(3), np.eye(3)])
    g, k = G.Graph(graph), node
    for _ in range(32):
        after = [ln for ln in graph.get("links", []) if ln["from"] == k and ln["in"] == "geometry"]
        k = next((ln["to"] for ln in after if graph["nodes"][ln["to"]]["type"] in ("transform_geometry", *SWAYS)), None)
        if k is None:
            break
        n = graph["nodes"][k]
        if n["type"] in SWAYS or n.get("flags", {}).get("bypass"):
            continue
        p = {**g.type_of(k).defaults, **n.get("params", {})}
        p = {a: tuple(v) if isinstance(v, list) else v for a, v in p.items()}
        P = np.asarray(g.type_of(k).cook(G.Ctx(k, frame), {"geometry": Geometry.from_points(P)}, p)["geometry"].P, float)
    return P


class PlantMode(DrawMode):
    KIND = "plant"
    NOTE = PLANT_NOTE
    KEYS = frozenset({Qt.Key.Key_B, Qt.Key.Key_T, Qt.Key.Key_Escape, Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight})

    grew = Signal()  # the wood is ready (sent by the thread that grew it)

    def __init__(self, win):
        super().__init__(win)
        self.grew.connect(self._fresh)
        self.node: str | None = None  # the Plant node being shaped
        self.tool, self.size, self.shoots = "branch", 0.4, 1.0
        self.wood: np.ndarray | None = None  # its joints, in the scene
        self.own = np.vstack([np.zeros(3), np.eye(3)])
        self.error = ""
        self._key, self._busy, self._got = "", False, None

    # -- which plant ---------------------------------------------------------------------------------------------------
    def plants(self) -> list[str]:
        """The trees and shrubs of the scene that stand alone."""
        from ..plants.presets import preset

        g = self.engine.scene.graph or {}
        out = []
        for k, n in g.get("nodes", {}).items():
            if n["type"] == "grow_plant" and (c := plant_chain(g, k)):
                first = g["nodes"][c[0]]
                if c[0] not in out and (first["type"] != "plant" or preset(first["params"].get("species", "oak")).form == "tree"):
                    out.append(c[0])
        return out

    def enter(self) -> bool:
        have = self.plants()
        if not have:
            self.win.notice("No tree to shape: add one from the Library's Plants. Plants of a scattered wood share their shapes and can't be drawn on one by one", 7000)
            return False
        picked = [c[0] for k in self.win.node_view.selected_nodes() if (c := plant_chain(self.engine.scene.graph, k)) and c[0] in have]
        if self.node not in have or picked:
            self.node = (picked or have[-1:])[0]
        self._key = ""
        self.ask()
        return super().enter()

    def summary(self) -> str:
        return f"{self.node or 'no plant'} · {self.tool}"

    def grown(self) -> str | None:
        g = self.engine.scene.graph
        c = plant_chain(g, self.node) if self.node is not None and self.node in g.get("nodes", {}) else []
        return next((ln["to"] for ln in g["links"] if c and ln["from"] == c[-1] and g["nodes"][ln["to"]]["type"] == "grow_plant"), None)

    # -- its wood ------------------------------------------------------------------------------------------------------
    def ask(self) -> None:
        """Grow the wood again when the plant changed, away from the window's own thread."""
        if self._got is not None:
            key, wood, own, error = self._got
            self._got = None
            if key == self._key:
                self.wood, self.own, self.error = wood, own, error
        g, end = self.engine.scene.graph, self.grown()
        if end is None or self._busy:
            return
        frame = float(getattr(self.win, "last_cooked", 0) or 0)
        key = hashlib.sha1(json.dumps([g["nodes"], g["links"], end], sort_keys=True, default=str).encode()).hexdigest()
        if key == self._key:
            return
        self._key, self._busy = key, True
        threading.Thread(target=self._run, args=(json.loads(json.dumps(g, default=str)), end, frame, key), daemon=True, name="plant-wood").start()

    def _run(self, g: dict, end: str, frame: float, key: str) -> None:
        from ..core import nodegraph as G
        from ..plants.plant import wood_of

        try:
            r = G.Graph(g).evaluate(plant_chain(g, end)[-1], frame=frame)["plant"]
            own = affine(g, end, frame)
            P = wood_of(r.species, r.age, r.seed, r.vigour, r.open_, r.around()).P
            self._got = (key, own[0] + P @ (own[1:] - own[0]), own, "")
        except Exception as e:  # noqa: BLE001 - said over the shot; the plant's node has the same badge
            self._got = (key, None, np.vstack([np.zeros(3), np.eye(3)]), str(e))
        finally:
            self._busy = False
        try:
            self.grew.emit()
        except RuntimeError:  # the window closed meanwhile
            pass

    def _fresh(self) -> None:
        if self.active and self.overlay is not None:
            self.overlay.update()

    def wait(self, timeout: float = 60.0) -> None:
        import time

        end = time.monotonic() + timeout
        self.ask()
        while (self._busy or self._got is not None) and time.monotonic() < end:
            time.sleep(0.01)
            self.ask()

    def inside(self, P) -> list:
        """Places of the scene in the plant's own metres."""
        A = self.own[1:] - self.own[0]
        return (np.linalg.solve(A.T, (np.asarray(P, float) - self.own[0]).T).T).tolist()

    def scale(self) -> float:
        """Metres of the scene to one of the plant's."""
        return float(np.cbrt(abs(np.linalg.det(self.own[1:] - self.own[0])))) or 1.0

    # -- strokes -------------------------------------------------------------------------------------------------------
    def joint(self, pos: QPointF, within: float) -> np.ndarray | None:
        """The wood nearest to a place in the shot; of wood about as near, what is in front."""
        if self.wood is None or not len(self.wood):
            return None
        xy, z = self.project(self.wood)
        d = np.hypot(xy[:, 0] - pos.x(), xy[:, 1] - pos.y())
        d[(z <= 0) | ~np.isfinite(d)] = np.inf
        best = float(d.min())
        if best > within:
            return None
        near = np.flatnonzero(d <= best + 3.0)
        return self.wood[near[np.argmin(z[near])]]

    def press(self, pos: QPointF) -> bool:
        self.ask()
        at = self.joint(pos, NEAR[self.tool])
        if at is None:
            if self.wood is None:
                self.win.notice(self.error or "Still growing its wood; try again in a moment", 3000)
            return False
        first = at if self.tool == "branch" else self.on_plane(pos, at)
        self.drag = {"through": at, "points": [first], "tool": self.tool}
        return True

    def move(self, pos: QPointF) -> bool:
        d = self.drag
        if d is None:
            return False
        if d["tool"] == "trim" and (at := self.joint(pos, NEAR["trim"])) is not None:
            d["through"] = at
        p = self.on_plane(pos, d["through"])
        last, now = (self.project([q])[0][0] for q in (d["points"][-1], p))
        apart = max(6.0, 0.4 * self.pixels(p)) if d["tool"] == "trim" else 6.0
        if float(np.hypot(*(now - last))) >= apart and np.isfinite(p).all():
            d["points"].append(p)
        return True

    def release(self, pos: QPointF) -> bool:
        self.move(pos)
        d, self.drag = self.drag, None
        if d is None or self.node is None or (d["tool"] == "branch" and len(d["points"]) < 2):
            return True
        if d["tool"] == "branch":
            self.win.send_args("plant_shape", {"node": self.node, "action": "branch", "points": self.inside(d["points"]), "shoots": self.shoots})
        else:
            self.win.send_args("plant_shape", {"node": self.node, "action": "cut", "points": self.inside(d["points"]), "size": self.size / self.scale()})
        return True

    def pixels(self, at) -> float:
        """The trimmer's radius in the shot."""
        r = np.asarray(self.view.camera.basis()[1], float)
        xy, _z = self.project([at, np.asarray(at) + r * self.size])
        v = float(np.linalg.norm(xy[1] - xy[0]))
        return v if np.isfinite(v) else 1.0

    def set_tool(self, tool: str) -> None:
        self.tool, self.drag = tool, None
        self.refresh()

    def set_size(self, size: float) -> None:
        self.size = float(np.clip(size, 0.01, 100.0))
        self.refresh()

    def set_shoots(self, v: float) -> None:
        self.shoots = float(np.clip(v, 0.0, 1.0))
        self.refresh()

    def clear(self) -> None:
        if self.node in self.engine.scene.graph.get("nodes", {}):
            self.win.send_args("plant_shape", {"node": self.node, "action": "clear"})

    def key(self, k, shift: bool) -> None:  # noqa: ARG002
        K = Qt.Key
        if k in (K.Key_B, K.Key_T):
            self.set_tool("branch" if k == K.Key_B else "trim")
        elif k == K.Key_Escape:
            self.drag = None
        else:
            self.set_size(self.size * (1.25 if k == K.Key_BracketRight else 0.8))

    def refresh(self) -> None:
        if self.active and self.node not in self.engine.scene.graph.get("nodes", {}):  # deleted, or another scene
            self.node, self.wood, self.drag = (self.plants()[-1:] or [None])[0], None, None
        super().refresh()

    # -- what is seen ----------------------------------------------------------------------------------------------------
    def paint(self, p: QPainter, w: int, h: int) -> None:
        super().paint(p, w, h)
        self.ask()
        d = self.drag
        if d is not None:
            xy, z = self.project(d["points"])
            if d["tool"] == "branch":
                self.lines(p, xy, z, False, "edit.select", 0.95)
            else:
                p.setPen(QPen(col("edit.select", 0.35), 1.2))
                for q, at in zip(xy, d["points"], strict=True):
                    r = self.pixels(at)
                    p.drawEllipse(QPointF(*q), r, r)
        if self.hover is not None:
            at = d["through"] if d is not None else self.joint(self.hover, NEAR[self.tool])
            if at is not None and self.tool == "trim":
                r = self.pixels(at)
                for width, colour in ((3.0, col("edit.keyline", 0.7)), (1.4, col("edit.select", 0.95))):
                    p.setPen(QPen(colour, width))
                    p.drawEllipse(self.hover, r, r)
            elif at is not None and d is None:
                self.dot(p, QPointF(*self.project([at])[0][0]), False)
        if self.wood is None:
            self.label(p, self.error[:160] or "Growing its wood", QPointF(12, h - 40))


class PlantBox(_Box):
    """Plant mode's box beside the shot."""

    def __init__(self, viewport, mode: PlantMode, stage=None):
        super().__init__(viewport, stage, "stagePlantBox", 300)
        self.mode = mode
        self.title = self.text("size.md", bold=True)
        self.lay.addWidget(self.title)
        row = QHBoxLayout()
        self.tools: dict[str, QToolButton] = {}
        for key, word, tip in (("branch", "Branch", "Drag from the wood outwards: a branch grows along the line  (B)"), ("trim", "Trim", "Drag over what should go  (T)")):
            b = QToolButton()
            b.setText(word)
            b.setToolTip(tip)
            b.setCheckable(True)
            b.setAutoRaise(True)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setObjectName("plantTool_" + key)
            b.clicked.connect(lambda _=False, k=key: mode.set_tool(k))
            row.addWidget(b)
            self.tools[key] = b
        row.addStretch(1)
        self.clear = QPushButton("Undo all shaping")
        self.clear.setToolTip("Takes away every branch drawn and every cut made on this plant")
        self.clear.clicked.connect(lambda _=False: mode.clear())
        row.addWidget(self.clear)
        self.lay.addLayout(row)
        nums = QHBoxLayout()
        self.boxes: dict[str, tuple[QLabel, QDoubleSpinBox]] = {}
        for key, word, tip, hi, step, fn in (("size", "Radius", "Radius of the trimmer, metres  ([ and ])", 100.0, 0.05, mode.set_size),
                                             ("shoots", "Side shoots", "Of drawn branches: 0 bare, 1 as many as the species would have", 1.0, 0.1, mode.set_shoots)):  # fmt: skip
            t, s = QLabel(word), QDoubleSpinBox()
            s.setRange(0.01 if key == "size" else 0.0, hi)
            s.setSingleStep(step)
            s.setDecimals(2)
            s.setToolTip(tip)
            s.setAccessibleName(word)
            s.setKeyboardTracking(False)
            s.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
            s.valueChanged.connect(fn)
            nums.addWidget(t)
            nums.addWidget(s, 1)
            self.boxes[key] = (t, s)
        self.lay.addLayout(nums)
        self.hide()

    def sync(self) -> None:
        m = self.mode
        if not m.active:
            self.hide()
            return
        self.title.setText(f"Shape {m.node or 'a plant'}")
        for k, b in self.tools.items():
            b.setChecked(k == m.tool)
        for k, v in (("size", m.size), ("shoots", m.shoots)):
            t, s = self.boxes[k]
            t.setVisible((k == "size") == (m.tool == "trim"))
            s.setVisible((k == "size") == (m.tool == "trim"))
            with QSignalBlocker(s):
                s.setValue(v)
        self.clear.setEnabled(any(n["type"] in ("plant_branches", "plant_trim") for k, n in m.engine.scene.graph.get("nodes", {}).items() if m.node and k in plant_chain(m.engine.scene.graph, m.node)))
        self.show()
        _fit(self)
        _place_right(self, self.viewport, self.stage)
