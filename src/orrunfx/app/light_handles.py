# SPDX-License-Identifier: GPL-3.0-or-later
"""Lamps on the stage (docs/plans/lighting.md, "App"): the lamp picked in the Lighting card is drawn as its
outline (an area's panel, a spot's cone, a point's bulb, a sun's arrow) with a move handle and an aim dot.

Drags go through the viewport's handle layer like a node's handles (handles_view.Drag): the move arrows and
planes move the lamp, the aim dot turns it to face a new point. The release is one ``set_light`` command (one undo
step); while the mouse moves only the drawing follows.
"""

from __future__ import annotations

import math

import numpy as np

from . import handles_view as HV

AIM = "aim"
SUN_SHOW = 2.5  # m: a sun has no place; its arrow is drawn this far up-light from the subject


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([0.0, 0.0, -1.0])


def _basis(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two axes across ``d`` (an area's X and Y edges, Blender-like: X stays level)."""
    up = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.99 else np.array([0.0, 1.0, 0.0])
    x = np.cross(up, d)
    x /= np.linalg.norm(x)
    return x, np.cross(d, x)


def outline(li: dict, origin: np.ndarray, n: int = 32) -> np.ndarray:
    """The lamp's outline as line segments (point pairs)."""
    kind = li.get("kind", "area")
    d = _unit(li.get("direction", (0.0, 0.0, -1.0)))
    x, y = _basis(d)
    segs: list[np.ndarray] = []

    def loop(pts):
        segs.extend(np.stack([pts, np.roll(pts, -1, 0)], 1).reshape(-1, 3))

    if kind == "area":
        sx = float(li.get("size", 1.0))
        sy = sx if li.get("shape", "square") in ("square", "disk") or float(li.get("size_y", 0.0)) <= 0 \
            else float(li.get("size_y", sx))
        if li.get("shape", "square") in ("disk", "ellipse"):
            t = np.linspace(0, 2 * math.pi, n, endpoint=False)
            loop(origin + np.outer(np.cos(t) * sx / 2, x) + np.outer(np.sin(t) * sy / 2, y))
        else:
            c = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
            loop(np.array([origin + a * sx / 2 * x + b * sy / 2 * y for a, b in c]))
        segs.extend([origin, origin + d * max(sx, sy) * 0.6])  # which way it shines
    elif kind == "spot":
        half = math.radians(float(li.get("spot_angle", 45.0))) / 2
        L = 0.6
        r = L * math.tan(min(half, math.radians(80)))
        t = np.linspace(0, 2 * math.pi, n, endpoint=False)
        ring = origin + d * L + np.outer(np.cos(t) * r, x) + np.outer(np.sin(t) * r, y)
        loop(ring)
        for p in ring[:: n // 4]:
            segs.extend([origin, p])
    elif kind == "point":
        r = max(float(li.get("size", 0.05)), 0.05)
        t = np.linspace(0, 2 * math.pi, n, endpoint=False)
        for a, b in ((x, y), (x, d), (y, d)):
            loop(origin + np.outer(np.cos(t) * r, a) + np.outer(np.sin(t) * r, b))
    else:  # sun: an arrow along its light
        tip = origin + d * 0.8
        segs.extend([origin, tip, tip, tip - d * 0.15 + x * 0.08, tip, tip - d * 0.15 - x * 0.08])
    return np.asarray(segs, float).reshape(-1, 3)


def place(li: dict, centre=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Where the lamp is drawn: its position, or for a sun a point up-light of ``centre``."""
    if li.get("kind") == "sun":
        return np.asarray(centre, float) - _unit(li.get("direction", (0.0, 0.0, -1.0))) * SUN_SHOW
    return np.asarray(li.get("position", (0.0, 0.0, 0.0)), float)


class LightGizmo(HV.Gizmo):
    """One lamp as the handle layer draws, picks and drags it (``light`` tells main_window's _on_handle)."""

    light = True

    def __init__(self, li: dict, centre=(0.0, 0.0, 1.0)):
        self.li = dict(li)
        self.centre = np.asarray(centre, float)
        super().__init__(str(li.get("name", "")), "light", {"kind": "move", "name": "light",
                                                             "origin": place(li, centre).tolist()})
        self.aim0: np.ndarray | None = None  # the aim dot where a drag started

    def aim_point(self, camera, h: int) -> np.ndarray:
        o = np.asarray(self.desc["origin"], float)
        return o + _unit(self.li.get("direction", (0.0, 0.0, -1.0))) * self.unit(camera, h) * 2.2

    def shapes(self, camera, h: int) -> list[HV.Shape]:
        o = np.asarray(self.desc["origin"], float)
        out = [HV.Shape("", "handle.box", lines=outline(self.li, o), width=1.5, alpha=0.9)]
        if self.li.get("kind") != "sun":  # a sun's place is only where it is drawn: it turns, it does not move
            out += super().shapes(camera, h)
        tip = self.aim_point(camera, h)
        out.append(HV.Shape(AIM, "handle.hot" if self.hot == AIM else "handle.center", lines=np.array([o, tip]),
                            dots=np.array([tip]), dot=HV.DOT_W * 1.2))
        return out

    def drag_values(self, part: str, args: dict, camera=None, h: int = 1) -> dict:
        """set_light values for a drag: {"position": ...} for the move parts, {"direction": ...} for the aim dot
        (it turns the lamp to shine from where it is towards the dragged point)."""
        o = place(self.li, self.centre)
        by = np.asarray(args.get("by", (0.0, 0.0, 0.0)), float)
        if part == AIM:
            if self.aim0 is None:
                self.aim0 = self.aim_point(camera, h) if camera is not None else o + _unit(self.li["direction"])
            to = np.asarray(args["to"], float) if "to" in args else self.aim0 + by
            return {"direction": _unit(to - o).tolist()}  # a sun: from its drawn place towards the point
        return {"position": (o + by).tolist()}

    def preview(self, values: dict) -> None:
        """Draw the lamp where a drag would put it (nothing is sent until the release)."""
        if "position" in values:
            self.desc = {**self._desc, "origin": list(values["position"])}
        if "direction" in values:
            self.li["direction"] = list(values["direction"])


__all__ = ["AIM", "LightGizmo", "outline", "place"]
