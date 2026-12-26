# SPDX-License-Identifier: GPL-3.0-or-later
"""Crack mode: drag a line over a breakable, and it breaks along it (docs/DESTRUCTION.md "Cracks where you draw them").

Lines are drawn on the breakable as it stands before it breaks. Every stroke is one ``crack_along`` command."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QPainter

from .draw_modes import DrawMode

NOTE = "Crack · drag over the solid to draw where it breaks · X takes the last line away · Tab: Object"
STEP_PX = 5.0  # between a stroke's points


def first_hit(o, d, v: np.ndarray, f: np.ndarray) -> tuple[float, np.ndarray] | None:
    """Where a ray first meets a mesh: (distance, place)."""
    o, d = np.asarray(o, float), np.asarray(d, float)
    a, e1, e2 = v[f[:, 0]], v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]
    h = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(det) > 1e-20
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = o - a
    u = np.einsum("ij,ij->i", s, h) * inv
    q = np.cross(s, e1)
    w = (q @ d) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    m = ok & (u >= -1e-9) & (w >= -1e-9) & (u + w <= 1 + 1e-9) & (t > 1e-9)
    if not m.any():
        return None
    k = float(t[m].min())
    return k, o + k * d


class CrackMode(DrawMode):
    KIND = "crack"
    NOTE = NOTE
    KEYS = frozenset({Qt.Key.Key_X, Qt.Key.Key_Delete, Qt.Key.Key_Escape})

    def __init__(self, win):
        super().__init__(win)
        self.target: str | None = None
        self._meshes: dict[str, tuple] = {}

    def solids(self) -> list:
        nodes = (self.engine.scene.graph or {"nodes": {}})["nodes"]
        return [b for b in self.engine.scene.breakables
                if b.name in nodes and "cracks" in nodes[b.name]["params"] and not b.fissure and b.name not in self.view.unseen]

    def enter(self) -> bool:
        S = self.solids()
        if not S:
            self.win.notice("Nothing to crack yet: add a Breakable, or make a model breakable, then draw on it", 7000)
            return False
        chosen = {*self.win.node_view.selected_nodes(), self.win.selected_node, self.win.selected}
        self.target = next((b.name for b in S if b.name in chosen), S[0].name if len(S) == 1 else None)
        return super().enter()

    def refresh(self) -> None:
        self._meshes.clear()
        if self.target is not None and self.solid() is None:
            self.target = None
        super().refresh()

    def solid(self, name: str | None = None):
        return next((b for b in self.solids() if b.name == (name or self.target)), None)

    def _mesh(self, b) -> tuple[np.ndarray, np.ndarray]:
        if b.name not in self._meshes:
            from ..destruction.build import world_mesh

            self._meshes[b.name] = world_mesh(b)
        return self._meshes[b.name]

    def summary(self) -> str:
        b = self.solid()
        if b is None:
            return "drag over a breakable"
        n = len(self.lines_of(b))
        return f"{b.name}, {n} line{'s' * (n != 1)}"

    def lines_of(self, b) -> list[np.ndarray]:
        from ..destruction.build import cracks_of

        try:
            c = cracks_of(b)
        except ValueError:
            return []
        return [] if c is None else [np.asarray(q, float) for q in c.lines]

    def on_solid(self, pos: QPointF, name: str | None = None) -> tuple[str, np.ndarray] | None:
        """The nearest breakable under a screen point (or only ``name``) and the place on it."""
        o, d = self.view._ray(pos)
        got = [(h[0], b.name, h[1]) for b in self.solids() if name in (None, b.name) and (h := first_hit(o, d, *self._mesh(b))) is not None]
        return min(got, key=lambda g: g[0])[1:] if got else None

    def press(self, pos: QPointF) -> bool:
        got = self.on_solid(pos)
        if got is None:
            return False
        self.target = got[0]
        self.drag = {"points": [got[1]], "at": pos}
        return True

    def move(self, pos: QPointF) -> bool:
        if self.drag is not None and np.hypot(pos.x() - self.drag["at"].x(), pos.y() - self.drag["at"].y()) >= STEP_PX:
            got = self.on_solid(pos, self.target)
            if got is not None:  # off the solid the line waits at its edge
                self.drag["points"].append(got[1])
                self.drag["at"] = pos
        return True

    def release(self, pos: QPointF) -> bool:
        self.move(pos)
        points, self.drag = self.drag["points"] if self.drag else [], None
        if len(points) > 1:
            self.win.send_args("crack_along", {"name": self.target, "points": np.round(points, 5).tolist()})
        return True

    def key(self, k, shift: bool) -> None:  # noqa: ARG002
        if k == Qt.Key.Key_Escape:
            self.drag = None
            return
        b = self.solid()
        lines = self.lines_of(b) if b is not None else []
        if not lines:
            return
        from dataclasses import replace

        from ..destruction import cracks as CR

        c = CR.parse(b.cracks)
        assert c is not None  # (it has lines)
        left = replace(c, lines=c.lines[:-1])
        self.win.send_args("set_node_param", {"name": b.name, "param": "cracks", "value": CR.text(left) if left.lines else ""})
        self.win._scene_changed(self.win.slider.value())

    def paint(self, p: QPainter, w: int, h: int) -> None:
        super().paint(p, w, h)
        b = self.solid()
        todo = self.lines_of(b) if b is not None else []
        if self.drag is not None:
            todo = [*todo, np.asarray(self.drag["points"], float)]
        for q in todo:
            xy, z = self.project(q)
            self.lines(p, xy, z, False, "edit.select", 0.95)
