# SPDX-License-Identifier: GPL-3.0-or-later
"""How taps, hoses and drains (docs/LIQUID.md) and pours of sand, snow and mud (docs/MPM.md) look in the viewport: line pairs showing the shape it comes in or goes out
through, and an arrow the way it goes. Never part of a render."""

from __future__ import annotations

import numpy as np

from ..coupling.forces import _rotate, at_frame
from ..scene.scene import TAP_FLOWS
from .force_view import _arrow, _ring

_CORNERS = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
_EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
BOX = _CORNERS[np.array(_EDGES).reshape(-1)]


def outline(p: dict) -> np.ndarray:
    """Line pairs in the shape's own frame, about its middle. ``p``: its values at the frame."""
    half = 0.5 * np.abs(np.asarray(p["hi"], float) - np.asarray(p["lo"], float)) + float(p.get("grow", 0.0))
    long = max(2.0 * float(half[:2].min()), 0.05)
    if p["shape"] == "sphere":
        c = _ring(1.0, 0.0)
        body = np.concatenate([c, c[:, [2, 0, 1]], c[:, [1, 2, 0]]]) * half
    elif p["shape"] == "cylinder":
        side = np.array([(x, y, z) for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1)) for z in (-1, 1)], float)
        body = np.concatenate([_ring(1.0, -1.0), _ring(1.0, 1.0), side]) * half
    else:
        body = BOX * half
    if p["flow"] == "outflow":  # in from both ends
        a = _arrow(half[2] + long, half[2])
        return np.concatenate([body, a, a * (1.0, 1.0, -1.0)])
    if float(p["speed"]) or not (float(p["push_out"]) or any(p["velocity"])):
        s = -1.0 if float(p["speed"]) < 0 else 1.0
        return np.concatenate([body, _arrow(s * half[2], s * (half[2] + long))])
    if not float(p["push_out"]):
        return body  # (its arrow points along the world's axes: ``lines``)
    a = _arrow(half[2], half[2] + long)
    ends = [a, a * (1.0, 1.0, -1.0)]
    for i, turn in ((0, [2, 1, 0]), (1, [0, 2, 1])):
        b = _arrow(half[i], half[i] + long)[:, turn]
        ends += [b, b * (np.arange(3) != i) - b * (np.arange(3) == i)]
    return np.concatenate([body, *ends])


def places(scene, frame: float, frames: dict | None = None) -> list[tuple[str, dict, np.ndarray, np.ndarray]]:
    """(name, values, middle, rotation matrix) of each tap, drain and pour at a frame. ``frames``: name -> (position, rotation
    matrix) of the boxes they ride on."""
    out = []
    for b in (*getattr(scene, "liquid_bodies", ()), *getattr(scene, "mpm_bodies", ())):
        if b.flow not in TAP_FLOWS:
            continue
        p = at_frame(b, frame)
        x, R = 0.5 * (np.asarray(p["lo"], float) + np.asarray(p["hi"], float)), _rotate(p["rotation"])
        ride = (frames or {}).get(p["attach_to"]) if p.get("attach_to") else None
        if ride is not None:
            x, R = np.asarray(ride[0], float) + ride[1] @ x, ride[1] @ R
        out.append((b.name, p, x, R))
    return out


def lines(scene, frame: float, frames: dict | None = None, hidden=()) -> list[tuple[str, bool, np.ndarray]]:
    """(name, on, world line pairs) of each tap, drain and pour that is not hidden."""
    out = []
    for n, p, x, R in places(scene, frame, frames):
        if n in hidden:
            continue
        pts = outline(p) @ R.T + x
        v = np.asarray(p["velocity"], float)
        if p["flow"] == "inflow" and np.any(v):
            half = 0.5 * float(np.abs(np.asarray(p["hi"], float) - np.asarray(p["lo"], float)).max())
            tip = x + v / np.linalg.norm(v) * 2.0 * half
            pts = np.concatenate([pts, [x, tip]])
        out.append((n, bool(p["on"]), pts.astype(np.float32)))
    return out
