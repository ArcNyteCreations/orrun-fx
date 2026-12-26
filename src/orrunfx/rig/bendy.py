# SPDX-License-Identifier: GPL-3.0-or-later
"""Bendy bones: a bone in several short pieces that lie along a smooth curve, from the bone before it to the one after it, with the
settings Blender's have (docs/POSING.md, "Bendy bones"). In a bone's own space it starts at 0 and points along Y."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# setting: (default, least, most)
SETTINGS = {
    "segments": (1, 1, 32),
    "ease_in": (1.0, 0.0, 10.0), "ease_out": (1.0, 0.0, 10.0),  # how long the curve's handles are, times the usual
    "roll_in": (0.0, -3600.0, 3600.0), "roll_out": (0.0, -3600.0, 3600.0),  # [degrees] twist at its start and end
    "curve_in_x": (0.0, -100.0, 100.0), "curve_in_z": (0.0, -100.0, 100.0),  # [m] its handles pushed to the side
    "curve_out_x": (0.0, -100.0, 100.0), "curve_out_z": (0.0, -100.0, 100.0),
}  # fmt: skip
KEYED = tuple(k for k in SETTINGS if k != "segments")
FINE = 32  # steps the curve is measured in, as many as Blender takes


@dataclass
class Beside:
    """The bone before or after, as this bone sees it: where its far end is, how it is turned, and whether it is bendy too."""

    far: np.ndarray
    turn: np.ndarray
    bendy: bool = False


def swing(d) -> np.ndarray:
    """The shortest turn from Y to the direction ``d``."""
    x, y, z = np.asarray(d, float) / max(float(np.linalg.norm(d)), 1e-12)
    if y < -1.0 + 1e-9:
        return np.diag([-1.0, -1.0, 1.0])
    k = 1.0 / (1.0 + y)
    return np.array([[1 - k * x * x, x, -k * x * z], [-x, y, -z], [-k * x * z, z, 1 - k * z * z]])


def spin(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _roll(turn: np.ndarray, d: np.ndarray) -> float:
    m = swing(d).T @ turn
    return math.atan2(m[0, 2], m[2, 2])


def _reach(a: np.ndarray, b: np.ndarray) -> float:
    """Handle length, in lengths of the bone, that makes the curve a part of a circle where it can be one."""
    c = float(np.clip(a @ b, -1.0, 1.0))
    if c > 1.0 - 1e-8:
        return 1.0 / 3.0
    if c < -1.0 + 1e-8:
        return 0.5
    half = math.acos(c) / 2.0
    return (1.0 - math.cos(half)) / (2.0 * math.sin(half) ** 2) / 0.75


def pieces(length: float, values: dict, before: Beside | None = None, after: Beside | None = None) -> np.ndarray:
    """(segments + 1, 4, 4): where the ends of the pieces are and how they are turned."""
    v = {k: values.get(k, d) for k, (d, _lo, _hi) in SETTINGS.items()}
    n, up = int(v["segments"]), np.array([0.0, 1.0, 0.0])
    a, b, r0, r1 = up, up, 0.0, 0.0
    if before is not None:
        d = before.far - (length * up if before.bendy else 0.0)
        if (long := float(np.linalg.norm(d))) > 1e-5 * length:
            a = -d / long
            r0 = 0.0 if before.bendy else _roll(before.turn, a)
    if after is not None:
        d = after.far - (0.0 if after.bendy else length * up)
        if (long := float(np.linalg.norm(d))) > 1e-5 * length:
            b = d / long
        d = after.far - length * up
        r1 = _roll(after.turn, d if np.linalg.norm(d) > 1e-5 * length else up)
    r1 = r0 + (r1 - r0 + math.pi) % (2 * math.pi) - math.pi
    r0, r1 = r0 + math.radians(v["roll_in"]), r1 + math.radians(v["roll_out"])
    k = _reach(a, b) * length
    p0, p3 = np.zeros(3), length * up
    p1 = p0 + a * k * v["ease_in"] + np.array([v["curve_in_x"], 0.0, v["curve_in_z"]])
    p2 = p3 - b * k * v["ease_out"] + np.array([v["curve_out_x"], 0.0, v["curve_out_z"]])
    t = np.linspace(0.0, 1.0, FINE + 1)
    at = _bezier(p0, p1, p2, p3, t)
    gone = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(at, axis=0), axis=1))])
    t = np.interp(np.linspace(0.0, gone[-1], n + 1), gone, t) if gone[-1] > 0 else np.linspace(0, 1, n + 1)
    at = _bezier(p0, p1, p2, p3, t)
    s = t[:, None]
    way = 3 * (1 - s) ** 2 * (p1 - p0) + 6 * (1 - s) * s * (p2 - p1) + 3 * s**2 * (p3 - p2)
    ends = {0: p1 - p0, n: p3 - p2}
    roll = np.linspace(r0, r1, n + 1)
    out = np.tile(np.eye(4), (n + 1, 1, 1))
    for i in range(n + 1):
        d = way[i] if np.linalg.norm(way[i]) > 1e-9 else ends.get(i, up)
        out[i, :3, :3], out[i, :3, 3] = swing(d if np.linalg.norm(d) > 1e-9 else up) @ spin(roll[i]), at[i]
    return out


def _bezier(a, b, c, d, t):
    s = t[:, None]
    return (1 - s) ** 3 * a + 3 * (1 - s) ** 2 * s * b + 3 * (1 - s) * s**2 * c + s**3 * d


def shares(y: np.ndarray, length: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """For points ``y`` along the bone: the end of a piece before each, and how far it is to the next (0 to 1)."""
    s = np.clip(np.asarray(y, float) / max(length, 1e-9), 0.0, 1.0) * n
    i = np.minimum(s.astype(int), n - 1)
    return i, s - i


__all__ = ["KEYED", "SETTINGS", "Beside", "pieces", "shares"]
