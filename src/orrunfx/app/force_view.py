# SPDX-License-Identifier: GPL-3.0-or-later
"""How force objects (docs/FORCES.md) look in the viewport: line pairs showing where one stands, which way it points and
how far it goes. Never part of a render."""

from __future__ import annotations

import numpy as np

from ..coupling.forces import at_frame, pose

RING = 32
SHOW = 1.0  # m: what has no end of its own (wind everywhere, a vortex without a top) is drawn this large


def _ring(r: float, z: float, n: int = RING) -> np.ndarray:
    a = np.linspace(0.0, 2.0 * np.pi, n + 1)
    p = np.stack([r * np.cos(a), r * np.sin(a), np.full(n + 1, z)], 1)
    return np.stack([p[:-1], p[1:]], 1).reshape(-1, 3)


def _arrow(z0: float, z1: float, x: float = 0.0, y: float = 0.0) -> np.ndarray:
    head = 0.18 * (z1 - z0)
    tip = (x, y, z1)
    return np.array([(x, y, z0), tip, tip, (x + 0.5 * head, y, z1 - head), tip, (x - 0.5 * head, y, z1 - head)])


def _ball(r: float) -> np.ndarray:
    c = _ring(r, 0.0)
    return np.concatenate([c, c[:, [2, 0, 1]], c[:, [1, 2, 0]]])


def _extent(p: dict) -> np.ndarray:
    """Where the falloff starts and ends (near and far)."""
    out = [np.zeros((0, 3))]
    ends = {"both": (-1, 1), "front": (1,), "back": (-1,)}[p["side"]]
    for r in (float(p["near"]), float(p["far"])):
        if r <= 0.0:
            continue
        if p["zone"] == "sphere":
            out.append(_ball(r))
            continue
        across = float(p["across_far"]) or float(p["across_near"])
        wide = across if p["zone"] == "tube" else r * np.tan(np.radians(min(across, 85.0)))
        for end in ends:
            out.append(_ring(wide or 0.25 * SHOW, end * r))
            if wide:
                foot = wide if p["zone"] == "tube" else 0.0
                rays = [((foot * x, foot * y, 0.0), (wide * x, wide * y, end * r)) for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1))]
                out.append(np.array(rays, float).reshape(-1, 3))
    return np.concatenate(out)


def _acting(p: dict) -> np.ndarray:
    """What a push, spring, drag, bend or turbulence acts from, and which way."""
    kind, r = p["type"], max(0.5 * float(p["radius"]), 0.1)
    if kind == "turbulence":
        t = np.linspace(0.0, 1.0, 49)
        curl = np.stack([r * t * np.cos(12.0 * t), r * t * np.sin(12.0 * t), 0 * t], 1)
        one = np.stack([curl[:-1], curl[1:]], 1).reshape(-1, 3)
        return np.concatenate([one, one[:, [2, 0, 1]], one[:, [1, 2, 0]]])
    if kind == "bend":
        return np.concatenate([_ring(r, 0.0), _arrow(-r, r)])
    if kind == "drag":
        return _ball(r)
    inward = kind == "spring" or float(p["push"]) < 0.0
    a = _arrow(2.0 * r, r) if inward else _arrow(r, 2.0 * r)
    at = p["acts_from"]
    if at == "direction" and kind == "push":
        return _arrow(r, -r) if inward else _arrow(-r, r)
    ends = np.concatenate([a, a * (1.0, 1.0, -1.0)])  # along z, both ways
    if at == "plane":
        s = 2.0 * r
        c = np.array([(-s, -s, 0), (s, -s, 0), (s, -s, 0), (s, s, 0), (s, s, 0), (-s, s, 0), (-s, s, 0), (-s, -s, 0)], float)
        return np.concatenate([c, ends])
    side = np.concatenate([ends[:, [2, 0, 1]], ends[:, [1, 2, 0]]])
    if at == "line":
        return np.concatenate([np.array([(0, 0, -2.0 * r), (0, 0, 2.0 * r)]), side])
    rest = [_ball(float(p["rest"]))] if kind == "spring" and float(p["rest"]) > 0.0 else []
    return np.concatenate([ends, side, *rest])


def outline(p: dict) -> np.ndarray:
    """Line pairs in the force's own frame (it points along +Z). ``p``: its values (``forces.at_frame``)."""
    r = float(p["radius"])
    if p["type"] == "magnet":
        half = 0.5 * max(float(p["height"]), r)
        a = np.linspace(0.0, 2.0 * np.pi, 9)[:-1]
        side = np.stack([r * np.cos(a), r * np.sin(a), 0 * a], 1)
        bars = np.stack([side - (0, 0, half), side + (0, 0, half)], 1).reshape(-1, 3)
        return np.concatenate([_ring(r, -half), _ring(r, 0.0), _ring(r, half), bars, _arrow(half, half + max(2.0 * r, 0.05))])
    if p["type"] in ("push", "spring", "drag", "bend", "turbulence"):
        return np.concatenate([_acting(p), _extent(p)])
    flip = np.array([1.0, 1.0, -1.0 if float(p["speed"]) < 0.0 and p["type"] == "wind" else 1.0])
    if p["type"] == "vortex":
        top = float(p["height"]) or max(4.0 * r, 0.3)
        turn = 3.0 * 2.0 * np.pi * (-1.0 if float(p["speed"]) < 0.0 else 1.0)
        t = np.linspace(0.0, 1.0, 97)
        spiral = np.stack([r * np.cos(turn * t), r * np.sin(turn * t), top * t], 1)
        down = float(p["lift"]) < 0.0
        axis = _arrow(top, 0.0) if down else _arrow(0.0, top)
        return np.concatenate([_ring(r, 0.0), _ring(r, top), np.stack([spiral[:-1], spiral[1:]], 1).reshape(-1, 3), axis])
    if p["shape"] == "ball":
        c = _ring(r, 0.0)
        return np.concatenate([c, c[:, [2, 0, 1]], c[:, [1, 2, 0]], _arrow(-0.7 * r, 0.7 * r)]) * flip
    if p["shape"] == "beam":
        far = min(float(p["reach"]) or np.inf, max(8.0 * r, SHOW))
        wide = r + np.tan(np.radians(float(p["spread"]))) * far
        rays = [((r * x, r * y, 0.0), (wide * x, wide * y, far)) for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1))]
        return np.concatenate([_ring(r, 0.0), _ring(wide, far), np.array(rays).reshape(-1, 3), _arrow(0.0, 0.8 * far)]) * flip
    gap = 0.25 * SHOW
    return np.concatenate([_arrow(-0.5 * SHOW, 0.5 * SHOW, x, y) for x, y in ((0, 0), (gap, gap), (-gap, gap), (gap, -gap), (-gap, -gap))]) * flip


def places(scene, frame: float, frames: dict | None = None) -> list[tuple[str, dict, np.ndarray, np.ndarray]]:
    """(name, values, position, rotation matrix) of each force at a frame. ``frames``: name -> (position, rotation matrix)
    of the boxes they ride on."""
    from ..camera import motion
    from ..core import attach as AT

    out = []
    on = AT.carried_names(getattr(scene, "graph", None))
    where = AT.Places(scene.graph, scene, frame, motion.of(scene)) if on else None
    for f in getattr(scene, "forces", ()):
        p = at_frame(f, frame)
        x, R = pose({**p, "attach_to": ""})
        ride = (frames or {}).get(p["attach_to"]) if p["attach_to"] else None
        if ride is not None:
            x, R = np.asarray(ride[0], float) + ride[1] @ x, ride[1] @ R
        if where is not None and f.name in on:
            at, turn, k = AT.split(where.carried(f.name))
            x, R = at + k * turn @ x, turn @ R
        out.append((f.name, p, x, R))
    return out


def lines(scene, frame: float, frames: dict | None = None, hidden=()) -> list[tuple[str, bool, np.ndarray]]:
    """(name, on, world line pairs) of each force that is not hidden."""
    return [(n, bool(p["on"]), (outline(p) @ R.T + x).astype(np.float32)) for n, p, x, R in places(scene, frame, frames)
            if n not in hidden]
