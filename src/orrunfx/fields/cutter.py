# SPDX-License-Identifier: GPL-3.0-or-later
"""One cutter as one node (Field Outline version 2): the drawn outline with its corners, floor bevel, wall, copies and
mirror, all exact shapes, so the live cutter changes one number at a time and can be opened again later.

Everything is built from an endless prism along the drawing plane's normal (exact 2D distances), cut to length by two
half spaces; the floor bevel is the seam of that cut."""

from __future__ import annotations

import numpy as np

STYLES = ("round", "flat")
MIRRORS = ("none", "x", "y", "xy")
COPIES = ("none", "line", "ring")
MAX_COPIES = 64
DEFAULTS = {"turn": 0.0, "corner": 0.0, "corner_style": "round", "cap": 0.0, "cap_style": "flat", "cap_end": "bottom",
            "wall": 0.0, "copies": "none", "count": 3, "step": (0.05, 0.0, 0.0), "ring_at": (0.0, 0.0, 0.0),
            "mirror": "none", "mirror_at": (0.0, 0.0, 0.0), "proud": 0.0}  # fmt: skip


def plain(p: dict) -> bool:
    """Nothing set that version 1 did not have: the same recipe as then."""
    return not (p["turn"] or p["corner"] or p["cap"] or p["wall"] or p["copies"] != "none" or p["mirror"] != "none")


def base_points(p: dict, lasso) -> np.ndarray | None:
    """The outline as a polygon round its own centre (counter-clockwise), or None for a circle."""
    w, h = float(p["size"][0]), float(p["size"][1])
    if p["shape"] == "circle":
        return None
    if p["shape"] == "box":
        return 0.5 * np.array([[-w, -h], [w, -h], [w, h], [-w, h]])
    if p["shape"] == "ngon":
        n = int(round(p["sides"]))
        a = 2 * np.pi * np.arange(n) / n + np.pi / 2
        return 0.5 * w * np.stack([np.cos(a), np.sin(a)], 1)
    pts = np.asarray(lasso(p["points"]), np.float64)
    x, y = pts.T
    return pts[::-1].copy() if (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() < 0 else pts


def corner_limit(pts: np.ndarray, style: str) -> float:
    """The largest corner size that leaves something of every side."""
    a = np.roll(pts, -1, 0) - pts
    size = np.linalg.norm(a, axis=1)
    u = a / size[:, None]
    back = np.roll(u, 1, 0)
    turn = np.arctan2(back[:, 0] * u[:, 1] - back[:, 1] * u[:, 0], (back * u).sum(1))  # at each point, > 0 outside corner
    use = np.tan(0.5 * np.clip(turn, 0.0, 3.0)) if style == "round" else (turn > 0.1).astype(float)
    need = use + np.roll(use, -1)
    ok = need > 1e-6
    r = 0.999 * float((size[ok] / need[ok]).min()) if ok.any() else 0.0
    if style == "flat" or _fits(pts, r):
        return r
    lo, hi = 0.0, r  # a thin neck: no rounder than half of it, or the outline would turn inside out there
    for _ in range(30):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if _fits(pts, m) else (lo, m)
    return 0.98 * lo


def _fits(pts: np.ndarray, r: float) -> bool:
    """Whether the polygon moved in by ``r`` is still ``r`` away from every side of the first."""
    q = inset(pts, r)
    b = np.roll(q, -1, 0) - q
    a = np.roll(pts, -1, 0) - pts
    if ((a * b).sum(1) < 0).any():
        return False
    q = np.concatenate([q + s * b for s in (0.0, 0.25, 0.5, 0.75)])
    t = np.clip(((q[:, None] - pts) * a).sum(-1) / (a * a).sum(-1), 0.0, 1.0)
    d = np.linalg.norm(q[:, None] - pts - t[..., None] * a, axis=-1).min(1)
    return bool((d > 0.999 * r).all())


def cut_corners(pts: np.ndarray, size: float) -> np.ndarray:
    """Every outside corner cut flat, ``size`` back along each side."""
    size = min(size, corner_limit(pts, "flat"))
    out = []
    for i, q in enumerate(pts):
        a, b = pts[i - 1] - q, pts[(i + 1) % len(pts)] - q
        a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
        if a[0] * b[1] - a[1] * b[0] < -np.sin(0.1) or (a @ b > 0 and a[0] * b[1] - a[1] * b[0] < 0):
            out += [q + size * a, q + size * b]
        else:
            out.append(q)
    return np.array(out)


def inset(pts: np.ndarray, by: float) -> np.ndarray:
    """The polygon with every side moved in by ``by``."""
    a = np.roll(pts, -1, 0) - pts
    n = np.stack([-a[:, 1], a[:, 0]], 1) / np.linalg.norm(a, axis=1)[:, None]  # into the shape
    n0 = np.roll(n, 1, 0)
    return pts + by * (n + n0) / np.maximum(1.0 + (n * n0).sum(1), 1e-3)[:, None]


def places(p: dict) -> list[tuple[np.ndarray, float, bool]]:
    """Where each copy goes in the drawing plane: (move, turn in degrees, mirrored)."""
    out = [(np.zeros(3), float(p["turn"]), False)]
    n = min(max(int(round(p["count"])), 1), MAX_COPIES)
    if p["copies"] == "line":
        out = [(i * np.asarray(p["step"], np.float64), out[0][1], False) for i in range(n)]
    elif p["copies"] == "ring":
        c = np.asarray(p["ring_at"], np.float64)
        for i in range(1, n):
            a = 2 * np.pi * i / n
            R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
            out.append((c - R @ c, out[0][1] + 360.0 * i / n, False))
    at = np.asarray(p["mirror_at"], np.float64)
    for ax in (0, 1):
        if "xy"[ax] in p["mirror"].replace("none", ""):
            more = []
            for t, turn, flip in out:
                m = t.copy()
                m[ax] = 2 * at[ax] - t[ax]
                more.append((m, (-turn if ax == 0 else 180.0 - turn), not flip))
            out += more
    return out


def recipe(p: dict, name: str, lasso) -> tuple[dict, dict]:
    """The recipe of the cutter in its own frame (drawing plane X and Y, centred on its thickness): (root, parts)."""
    t = float(p["size"][2])
    pts = base_points(p, lasso)
    long = 4.0 * (t + float(np.max(p["size"][:2])))  # endless, for everything the cut to length leaves
    p = dict(p)
    for k in ("corner", "cap"):  # one size for every edge, where these have none of their own
        if not p[k] and float(p["corner_radius"]) > 0:
            p[k], p[f"{k}_style"] = float(p["corner_radius"]), "round"
    corner, cap, wall = float(p["corner"]), float(p["cap"]), float(p["wall"])
    parts: dict = {}

    def add(node):
        k = f"{name}:{len(parts)}"
        parts[k] = node
        return k

    def prism(q, grow):
        if q is None:
            return {"kind": "cylinder", "radius": 0.5 * float(p["size"][0]) + grow, "height": long}
        return {"kind": "profile", "mode": "extrude", "points": q.tolist(), "depth": long}

    roots = []
    for move, turn, flip in places(p):
        q, grow = pts, 0.0
        if q is not None:
            if flip:
                q = (q * [-1.0, 1.0])[::-1]
            if corner > 0 and p["corner_style"] == "flat":
                q = cut_corners(q, corner)
            elif corner > 0:
                grow = min(corner, corner_limit(q, "round"))
                q = inset(q, grow)
        body = add(prism(q, 0.0))
        if grow > 0:
            body = add({"kind": "offset", "child": body, "amount": grow})
        if wall > 0:
            hole = add(prism(q, 0.0))
            hole = add({"kind": "offset", "child": hole, "amount": grow - wall})
            body = add({"kind": "subtract", "children": [body, hole]})
        up = add({"kind": "halfspace", "normal": [0.0, 0.0, 1.0], "offset": 0.5 * t})
        down = add({"kind": "halfspace", "normal": [0.0, 0.0, -1.0], "offset": 0.5 * t})
        end, other = (up, down) if p["cap_end"] == "top" else (down, up)
        seam = {} if cap <= 0 else {"blend": "chamfer" if p["cap_style"] == "flat" else "round", "radius": min(cap, 0.999 * t)}
        # the ends come first: far past them the answer is then the way to the end, not to the endless prism's side,
        # which would leave bricks standing in the air
        body = add({"kind": "intersect", "children": [end, body], **seam})
        node = {"kind": "intersect", "children": [other, body]}
        tf = {}
        if np.any(move):
            tf["translate"] = [float(v) for v in move]
        if turn:
            tf["rotate"] = [0.0, 0.0, float(turn)]
        if tf:
            node["transform"] = tf
        roots.append(add(node))
    return {"kind": "union", "children": roots}, parts


__all__ = ["COPIES", "DEFAULTS", "MIRRORS", "STYLES", "base_points", "plain", "recipe"]
