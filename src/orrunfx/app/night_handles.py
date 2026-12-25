# SPDX-License-Identifier: GPL-3.0-or-later
"""The picked moon in the view: its rim, a dot in the middle that drags it across the sky, and a dot on the rim for its size.
A moon has no place, only a direction, so it is drawn far away in that direction from whichever camera looks."""

from __future__ import annotations

import math

import numpy as np

from . import handles_view as HV

FAR = 200.0  # m: how far off it is drawn; only the direction counts


def towards(azimuth: float, elevation: float) -> np.ndarray:
    a, e = math.radians(azimuth), math.radians(elevation)
    return np.array([math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e)])


class MoonGizmo(HV.Gizmo):
    """One moon as the handle layer draws, picks and drags it (``light`` tells main_window's _on_handle)."""

    light = True
    command = "set_moon"

    def __init__(self, moon: dict, camera):
        self.m = dict(moon)
        self.eye = np.asarray(camera.eye(), float)
        self.start: dict | None = None  # the moon where a drag began
        super().__init__(moon["name"], "moon", {"kind": "move", "name": "moon", "origin": self._at(self.m).tolist()})

    def _at(self, m: dict) -> np.ndarray:
        return self.eye + FAR * towards(m["azimuth"], m["elevation"])

    def _rim(self, m: dict, right) -> np.ndarray:
        """The point of its rim on the screen's right."""
        d = towards(m["azimuth"], m["elevation"])
        side = np.asarray(right, float) - float(np.asarray(right, float) @ d) * d
        side /= max(float(np.linalg.norm(side)), 1e-9)
        a = math.radians(0.5 * m["size"])
        return self.eye + FAR * (math.cos(a) * d + math.sin(a) * side)

    def shapes(self, camera, h: int) -> list[HV.Shape]:
        self.eye = np.asarray(camera.eye(), float)
        o = self._at(self.m)
        self.desc = {**self._desc, "origin": o.tolist()}
        d = towards(self.m["azimuth"], self.m["elevation"])
        a = math.radians(0.5 * self.m["size"])
        rim = HV.circle(self.eye + FAR * math.cos(a) * d, d, FAR * math.sin(a), 96)
        tint = lambda part, plain: "handle.hot" if self.hot == part else plain  # noqa: E731
        return [HV.Shape("", "handle.box", lines=rim, width=1.5, alpha=0.9),
                HV.Shape("size", tint("size", "handle.box"), dots=np.array([self._rim(self.m, camera.basis()[1])])),
                HV.Shape("center", tint("center", "handle.center"), dots=np.array([o]), dot=HV.DOT_W * 1.2)]

    def drag_values(self, part: str, args: dict, camera=None, h: int = 1) -> dict:
        """set_moon values for a drag: where it stands, or how wide it is."""
        m = self.start = self.start or dict(self.m)
        by = np.asarray(args.get("by", (0.0, 0.0, 0.0)), float)
        if part == "size":
            right = camera.basis()[1] if camera is not None else np.cross(towards(m["azimuth"], m["elevation"]), [0.0, 0.0, 1.0])
            p = self._rim(m, right) + by - self.eye
            cos = float(p @ towards(m["azimuth"], m["elevation"])) / max(float(np.linalg.norm(p)), 1e-9)
            from ..core.lighting_commands import MOON_LIMITS

            lo, hi = MOON_LIMITS["size"]
            return {"size": round(min(max(2.0 * math.degrees(math.acos(max(-1.0, min(1.0, cos)))), lo, 0.05), hi), 3)}
        p = self._at(m) + by - self.eye
        flat = math.hypot(p[0], p[1])
        az = math.degrees(math.atan2(p[0], p[1])) if flat > 1e-9 else m["azimuth"]
        return {"azimuth": round(az, 3), "elevation": round(math.degrees(math.atan2(p[2], flat)), 3)}

    def preview(self, values: dict) -> None:
        self.start = self.start or dict(self.m)
        self.m.update(values)


__all__ = ["MoonGizmo", "towards"]
