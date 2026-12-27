# SPDX-License-Identifier: GPL-3.0-or-later
"""The handle of an object's joint (docs/CONSTRAINTS.md, "Joints"): a ring round the hinge, an arrow along the slide."""

from __future__ import annotations

import numpy as np

from ..core import constraints as CN
from . import handles_view as HV

PARTS = {"hinge": ("value",), "slider": ("value",), "piston": ("value", "value_2"), "ball": ("value", "value_2", "value_3")}
TOKENS = {"value": "axis.z", "value_2": "axis.x", "value_3": "axis.y"}


def slides(moves: str, part: str) -> bool:
    return part == "value" and moves in ("slider", "piston")


class ObjectJointGizmo(HV.Gizmo):
    """What an object's joint turns or slides, to drag."""

    object_joint = True

    def __init__(self, key: str, c: dict, values: dict[str, float], F: np.ndarray):
        self.c, self.values, self.F = c, dict(values), F
        size = float(np.cbrt(abs(np.linalg.det(F[:3, :3])))) or 1.0
        self.per_metre = size
        self.origin = F[:3, :3] @ np.asarray(CN.of(c, "anchor"), float) + F[:3, 3]
        axis = np.asarray(CN.of(c, "axis"), float)
        axis = axis / np.linalg.norm(axis)
        side = np.cross(axis, np.eye(3)[int(np.argmin(np.abs(axis)))])
        side /= np.linalg.norm(side)
        self.way = {p: F[:3, :3] @ v / size for p, v in (("value", axis), ("value_2", side), ("value_3", np.cross(axis, side)))}
        if CN.of(c, "moves") == "piston":
            self.way["value_2"] = self.way["value"]
        super().__init__(key, "joint", {"kind": "joint", "name": c["id"], "origin": self.origin.tolist(), "parts": list(PARTS[CN.of(c, "moves")])})

    def _tip(self, L: float) -> np.ndarray:
        return self.origin + self.way["value"] * (L + self.values["value"] * self.per_metre)

    def part_desc(self, part: str) -> dict:
        d = {"name": self.node, "origin": self.origin.tolist()}
        if slides(CN.of(self.c, "moves"), part):
            return {**d, "kind": "length", "tip": self.origin.tolist(), "axis": self.way["value"].tolist()}
        return {**d, "kind": "rotate", "axes": {part: self.way[part].tolist()}, "angles": {part: self.values[part]}}

    def shapes(self, camera, h: int) -> list[HV.Shape]:
        L, o, out = self.unit(camera, h), self.origin, [HV.Shape("", "handle.center", dots=np.array([self.origin]))]
        moves = CN.of(self.c, "moves")
        for part in PARTS[moves]:
            way = self.way[part]
            if slides(moves, part):
                tip = self._tip(L)
                out.append(HV.Shape(part, TOKENS[part], lines=np.array([o, tip]), dots=np.array([tip])))
                continue
            out.append(HV.Shape(part, TOKENS[part], lines=HV.circle(o, way, L * (0.85 if part == "value" else 0.7))))
        for s in out:
            if s.part and s.part == self.hot:
                s.token, s.alpha = "handle.hot", 1.0
        return out

    def after(self, part: str, args: dict) -> float:
        """The value a drag asks for, inside the joint's limits."""
        c, v = self.c, self.values[part]
        if "by" in args:
            v += float(args["by"])
        else:
            v += float((np.asarray(args["to"], float) - self.origin) @ self.way["value"]) / self.per_metre
        if CN.of(c, "limited"):
            if part == "value":
                v = min(max(v, CN.of(c, "lower")), CN.of(c, "upper"))
            elif CN.of(c, "moves") == "piston":
                v = min(max(v, CN.of(c, "lower_2")), CN.of(c, "upper_2"))
            else:
                v = min(max(v, -abs(CN.of(c, "upper_2"))), abs(CN.of(c, "upper_2")))
        return v


def gizmo(win, key: str | None) -> ObjectJointGizmo | None:
    """The handle of the joint of what is selected, at the frame on screen."""
    data = win.engine.scene.graph
    c = next((c for c in CN.rows(data, key) if c["type"] == "joint" and not c.get("mute")), None) if key and data else None
    if c is None or key is None:
        return None
    at = win.engine._places(float(win.slider.value()))
    return ObjectJointGizmo(key, c, {p: at.number(key, c, p) for p in ("value", "value_2", "value_3")}, at.hung(key))


def on_drag(win, g: ObjectJointGizmo, part: str, args: dict, final: bool) -> None:
    v = g.after(part, args)
    unit = "m" if slides(CN.of(g.c, "moves"), part) else "°"
    win.status_left.setText(f"{win.ops._word(g.node)}: {v:.3f} m" if unit == "m" else f"{win.ops._word(g.node)}: {v:.1f}°")
    if final:
        now = next((c for c in win.engine.object_constraints(g.node)["constraints"] if c["id"] == g.c["id"]), None)
        if now is not None:
            win._graph_edit("set_constraint", object=g.node, constraint=g.c["id"], values={part: round(v, 5)},
                            **({"frame": float(win.slider.value())} if part in now["keyed"] else {}))  # fmt: skip


__all__ = ["ObjectJointGizmo", "gizmo", "on_drag"]
