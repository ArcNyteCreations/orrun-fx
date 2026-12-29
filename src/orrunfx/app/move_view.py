# SPDX-License-Identifier: GPL-3.0-or-later
"""Animate to Point in the window (docs/MOVE.md): its way drawn in the view with a dot to drag at the start, the end
and the middle, and its section in the sidebar.

``core/move_commands.py`` makes the move; ``object_ops.py`` lets the picked object follow the mouse to where it goes."""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QComboBox, QPushButton

from ..core import handles as H
from ..core import move_nodes as M
from . import handles_view as HV

TYPES = tuple(M.TYPES.values())
FIRST = ("start_frame", "seconds", "ease", "ease_at", "repeat", "face", "front", "turn", "bob", "bob_seconds", "start", "end", "bend")
TICKS = 40  # at most so many dots along the way


class WayGizmo(HV.Gizmo):
    """One of a move's three handles. All three share ``p``, the move's settings, so the way follows whichever is dragged.
    The picked one has arrows; the others are a dot, which slides facing the camera."""

    way = True

    def __init__(self, node: str, node_type: str, name: str, p: dict, picked: bool, fps: float):
        super().__init__(node, node_type, H.describe(H.spec(node_type, name), p))
        self.p, self.picked, self.fps, self.handle = p, picked, fps, name

    def shapes(self, camera, h: int) -> list[HV.Shape]:
        self.desc = H.describe(H.spec(self.node_type, self.handle), self.p)
        out = []
        if self.handle == "end":  # one of the three draws the way
            line = M.path(self.p)
            out.append(HV.Shape("", "handle.box", lines=np.repeat(line, 2, axis=0)[1:-1], width=2.0, alpha=0.9))
            out.append(HV.Shape("", "handle.box", dots=self.ticks(), dot=4.0, alpha=0.9))
        if self.picked:
            return out + super().shapes(camera, h)
        o = np.asarray(self.desc["origin"], float)
        out.append(HV.Shape("center", "handle.hot" if self.hot == "center" else "handle.center", dots=np.array([o]), dot=HV.DOT_W * 1.2))
        return out

    def ticks(self) -> np.ndarray:
        """Where it is at even times: close together is slow, far apart is fast."""
        n = int(min(max(round(self.p["seconds"] * 6), 4), TICKS))
        one = {**self.p, "repeat": "once", "bob": 0.0}
        f0, f1 = self.p["start_frame"], self.p["start_frame"] + self.p["seconds"] * self.fps
        pivot = np.asarray(self.p["pivot"], float)
        out = []
        for f in np.linspace(f0, f1, n + 1):
            R, shift = M.at(one, float(f), self.fps)
            out.append(R @ pivot + shift)
        return np.asarray(out)


def gizmos(node: str, node_type: str, p: dict, active: str, fps: float) -> list[WayGizmo]:
    """The handles of a move, the picked one last so that its arrows are drawn over the way."""
    p = dict(p)
    names = [s.name for s in H.specs(node_type, p)]
    return [WayGizmo(node, node_type, n, p, n == active, fps) for n in sorted(names, key=lambda n: (n == active, n))]


def carrier(win, key: str) -> str | None:
    """The Move that ends an object's chain."""
    node = win.ops.end(key)
    return node if node and win.ops.graph["nodes"][node]["type"] in TYPES else None


def start_button(win) -> QPushButton:
    """The button that makes a shape travel to a point."""
    b = QPushButton("Animate to Point…")
    b.setObjectName("moveStart")
    b.setToolTip("Click where it should end up, and it travels there along a path you can bend. It sets off at the frame on screen and takes 2 seconds,\n"
                 "which you can change here afterwards")
    b.clicked.connect(lambda: win.ops.start("move", travel=True))
    return b


def section(win, key: str):
    """The sidebar's Animate to Point section of a shape that travels: its settings."""
    from .main_window import NODE_OWNER
    from .widgets import PropPanel

    panel = PropPanel("Animate to Point")
    node = carrier(win, key) or ""
    n = win.engine.get_node(node)
    specs = M.PARAMS
    win._rows(panel, n["type"], NODE_OWNER + node, win._values_now(node, n["params"]), [k for k in FIRST if k in specs], specs)
    for c in panel.findChildren(QComboBox):  # a long choice must not make the sidebar wider
        c.setMinimumWidth(80)
    b = QPushButton("Remove Animation")
    b.setObjectName("moveRemove")
    b.setToolTip("It stays where it was made, and moves no more")
    b.clicked.connect(lambda: win._graph_edit("stop_moving", name=node))
    panel.body_layout.addWidget(b)
    return panel


__all__ = ["WayGizmo", "carrier", "gizmos", "section"]
