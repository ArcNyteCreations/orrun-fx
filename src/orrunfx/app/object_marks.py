# SPDX-License-Identifier: GPL-3.0-or-later
"""What an object's display settings (scene/object_props.py, the Lens's Viewport display tray) draw in the viewport: its name, axes,
wires and bounds, drawn as wires or as its bounds alone, in front of everything, and the path it moves on."""

from __future__ import annotations

import math

import numpy as np

from ..render.object_settings import gone, owner, props

SHOWN = ("show_name", "show_axes", "show_wire", "show_bounds", "show_in_front", "display_as", "motion_path")
CUBE = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
CUBE_TRIS = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def hidden(scene) -> frozenset:
    """Objects switched off in the viewport."""
    return gone(scene, True) if scene is not None else frozenset()


def locked(scene) -> frozenset:
    """Objects a click or a box in the view passes by: switched off by their own setting or by their groups."""
    from ..core import groups

    if scene is None:
        return frozenset()
    return frozenset(n for n, p in props(scene).items() if p.get("selectable") is False) | groups.off(getattr(scene, "graph", None), "pick")


def empty_lines(place: np.ndarray, size: float, show) -> np.ndarray:
    """An empty's mark, or a reference picture's edge, as line pairs in the world."""
    if not isinstance(show, str):
        return show.outline(place)
    t = np.linspace(0, 2 * np.pi, 33)
    ring = np.stack([np.cos(t), np.sin(t), 0 * t], 1)
    ring = np.repeat(ring, 2, 0)[1:-1]
    if show == "cube":
        k = [(a, b) for a in range(8) for b in range(a + 1, 8) if np.sum(CUBE[a] != CUBE[b]) == 1]
        pts = CUBE[np.array(k).reshape(-1)]
    elif show == "sphere":
        pts = np.concatenate([ring, ring[:, [0, 2, 1]], ring[:, [2, 0, 1]]])
    elif show == "circle":
        pts = ring
    elif show == "arrow":
        pts = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 1], [0.12, 0, 0.8], [0, 0, 1], [-0.12, 0, 0.8], [0, 0, 1], [0, 0.12, 0.8], [0, 0, 1], [0, -0.12, 0.8]])
    else:
        pts = np.stack([-np.eye(3), np.eye(3)], 1).reshape(-1, 3)
    return ((pts * size) @ place[:3, :3].T + place[:3, 3]).astype(np.float32)


def undrawn(scene) -> frozenset:
    """Objects whose own surface is not drawn: their wires or bounds stand for them."""
    return frozenset(n for n, p in props(scene).items() if p.get("display_as") in ("WIRE", "BOUNDS")) if scene is not None else frozenset()


def solid(scene, name: str) -> bool:
    return scene is not None and props(scene).get(name, {}).get("display_as") == "SOLID"


def colour_of(scene, name: str | None) -> tuple | None:
    """The colour the object was given for the Color view, or None."""
    c = props(scene).get(name, {}).get("colour") if scene is not None and name else None
    return None if c is None else tuple(map(float, c[:3]))


# -- its shape at a frame -------------------------------------------------------------------------------------------------------
def surface(scene, snap, name: str) -> tuple[np.ndarray, np.ndarray] | None:
    """(points, triangles) of the object as drawn, or None for one made of particles or gas."""
    from .picking import object_boxes

    for n, c, R, half in object_boxes(scene, snap, ()):
        if n == name and any(b.name == name for b in scene.rigid_boxes):
            return (CUBE * half) @ np.asarray(R).T + c, CUBE_TRIS
    if snap is None:
        return None
    m = (getattr(snap, "characters", None) or {}).get(name, {}).get("mesh")
    if m:
        return np.asarray(m["points"]), np.asarray(m["triangles"])
    c = (getattr(snap, "cloth", None) or {}).get(name)
    if c:
        return np.asarray(c["points"]), np.asarray(c["triangles"])
    for group in ("sheets", "seas"):
        for k, (pts, tris) in (getattr(snap, group, None) or {}).items():
            if owner(k, (name,)) == name:
                return np.asarray(pts), np.asarray(tris)
    brk = next((b for b in getattr(scene, "breakables", ()) if b.name == name and b.solver == "rigid"), None)
    if brk is not None:
        return _pieces(scene, snap, brk)
    return None


def _pieces(scene, snap, brk) -> tuple[np.ndarray, np.ndarray] | None:
    from ..destruction.build import break_up
    from ..render.object_settings import _bodies
    from .viewport import quat_to_matrix

    try:
        fr = break_up(brk)
    except (ValueError, KeyError):
        return None
    rows, bodies = _bodies(scene, brk.name), getattr(snap, "bodies", None)
    pts, tris, base = [], [], 0
    for p, k in zip(fr.pieces, rows, strict=False):
        at = bodies[k] if bodies is not None and k < len(bodies) else np.array([*p.centre, 0, 0, 0, 1.0])
        pts.append(np.asarray(p.vertices, float) @ quat_to_matrix(at[3:]).T + at[:3])
        tris.append(np.asarray(p.faces, int) + base)
        base += len(p.vertices)
    return (np.concatenate(pts), np.concatenate(tris)) if pts else None


def loose(scene, snap, name: str) -> np.ndarray | None:
    """The particles of an object that has no surface."""
    if snap is None:
        return None
    rec = (getattr(snap, "mpm", None) or {}).get(name)
    if rec is not None:
        return np.asarray(rec[0])
    if any(f.name == name for f in getattr(scene, "fluids", ())) and getattr(snap, "points", None) is not None:
        return np.asarray(snap.points)
    if any(d.name == name for d in getattr(scene, "gas_domains", ())) and getattr(snap, "gas_points", None) is not None:
        return np.asarray(snap.gas_points)
    return None


def frame_of(scene, snap, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(centre, rotation, half size) of its box: turned with it when it is a body, along the world's axes otherwise."""
    from .picking import object_boxes

    for n, c, R, half in object_boxes(scene, snap, ()):
        if n == name:
            return np.asarray(c, float), np.asarray(R, float), np.asarray(half, float)
    s = surface(scene, snap, name)
    pts = s[0] if s is not None else loose(scene, snap, name)
    if pts is None or not len(pts):
        return None
    lo, hi = np.min(pts, 0).astype(float), np.max(pts, 0).astype(float)
    return 0.5 * (lo + hi), np.eye(3), 0.5 * (hi - lo)


# -- lines ----------------------------------------------------------------------------------------------------------------------
def _ring(n: int = 32) -> np.ndarray:
    a = np.linspace(0.0, 2.0 * math.pi, n + 1)
    return np.repeat(np.c_[np.cos(a), np.sin(a)], 2, 0)[1:-1]


def bounds_lines(shape: str, half) -> np.ndarray:
    """Line pairs of a bounding shape about the origin."""
    half = np.maximum(np.asarray(half, float), 1e-6)
    x, y, z = half
    c = _ring()
    flat = lambda r, h: np.c_[c * r, np.full(len(c), h)]  # noqa: E731
    r = max(x, y)
    if shape == "SPHERE":
        r = float(half.max())
        return np.concatenate([np.insert(c * r, k, 0.0, 1) for k in range(3)])
    posts = np.array([[r, 0], [-r, 0], [0, r], [0, -r]], float)
    if shape == "CYLINDER":
        return np.concatenate([flat(r, -z), flat(r, z), np.array([[*p, s * z] for p in posts for s in (-1, 1)])])
    if shape == "CONE":
        return np.concatenate([flat(r, -z), np.array([q for p in posts for q in ([*p, -z], [0.0, 0.0, z])])])
    if shape == "CAPSULE":
        h = max(z - r, 0.0)
        out = [flat(r, -h), flat(r, h), np.array([[*p, s * h] for p in posts for s in (-1, 1)])]
        for k in (0, 1):  # half circles over the ends
            for s in (1.0, -1.0):
                a = np.linspace(0.0, math.pi, 17)
                arc = np.zeros((17, 3))
                arc[:, k], arc[:, 2] = r * np.cos(a), s * (h + r * np.sin(a))
                out.append(np.repeat(arc, 2, 0)[1:-1])
        return np.concatenate(out)
    e = [(i, j) for i in range(8) for j in range(i) if np.abs(CUBE[i] - CUBE[j]).sum() == 2]
    return (CUBE[np.array(e)] * half).reshape(-1, 3)


def edges(points, tris) -> np.ndarray:
    """Line pairs of a mesh's edges, each once."""
    t = np.asarray(tris, np.int64).reshape(-1, 3)
    e = np.sort(np.concatenate([t[:, :2], t[:, 1:], t[:, ::2]]), 1)
    n = int(t.max()) + 1 if len(t) else 1
    k = np.unique(e[:, 0] * n + e[:, 1])
    return np.asarray(points)[np.stack([k // n, k % n], 1)].reshape(-1, 3)


def marks(scene, snap, unseen=(), wire_mode: bool = False) -> list[tuple]:
    """[(line pairs, colour token, alpha, hidden by what is in front)] of every object that shows something."""
    if scene is None:
        return []
    out = []
    for name, p in props(scene).items():
        if name in unseen or not any(k in p for k in SHOWN):
            continue
        deep = not p.get("show_in_front")
        how = p.get("display_as")
        box = frame_of(scene, snap, name)
        if box is None:
            continue
        c, R, half = box
        if p.get("show_bounds") or how == "BOUNDS":
            out.append((bounds_lines(p.get("bounds_type", "BOX"), half) @ R.T + c, "text.dim", 0.9, deep))
        if (p.get("show_wire") or how == "WIRE") and not wire_mode:
            s = surface(scene, snap, name)
            if s is not None and len(s[1]):
                lines = bounds_lines("BOX", half) @ R.T + c if s[1] is CUBE_TRIS else edges(*s)
                out.append((lines, "text.dim", 0.9 if how == "WIRE" else 0.45, deep))
        if p.get("show_axes"):
            r = max(1.5 * float(half.max()), 0.05)
            out += [(np.array([c, c + r * R[:, k]]), tone, 1.0, False) for k, tone in enumerate(("axis.x", "axis.y", "axis.z"))]
    return out


def labels(scene, snap, unseen=()) -> list[tuple]:
    """[(name, world place)] of the objects that show their name."""
    if scene is None:
        return []
    named = [n for n, p in props(scene).items() if p.get("show_name") and n not in unseen]
    return [(n, b[0]) for n in named if (b := frame_of(scene, snap, n)) is not None]


def in_front(scene, snap, unseen=()) -> list[tuple]:
    """[(name, points, triangles)] of the objects drawn over everything."""
    if scene is None:
        return []
    want = [n for n, p in props(scene).items() if p.get("show_in_front") and n not in unseen and p.get("display_as") not in ("WIRE", "BOUNDS")]
    return [(n, *s) for n in want if (s := surface(scene, snap, n)) is not None and len(s[1])]


# -- the path it moves on ----------------------------------------------------------------------------------------------------------
def key_frames(scene, name: str) -> list[float]:
    from ..scene.anim_store import scene_store

    chans = scene_store(scene, {name}).get("channels") or {}
    keys = [k for c in chans.values() for k in (c.get("keys") or [] if isinstance(c, dict) else c)]
    return sorted({float(k["frame"] if isinstance(k, dict) else k[0]) for k in keys})


class Paths:
    """Motion paths from the recorded frames. A frame's place is worked out once."""

    def __init__(self) -> None:
        self.at: dict[tuple, tuple] = {}  # (object, frame) -> (that frame's snapshot, its centre)

    def points(self, scene, frames: dict, name: str, p: dict) -> tuple[list[int], np.ndarray]:
        how = p.get("motion_path_range", "SCENE")
        lo, hi = 0, max(frames, default=0)
        if how == "MANUAL":
            lo, hi = p.get("motion_path_start", 1), p.get("motion_path_end", 250)
        elif how == "KEYS":
            keys = key_frames(scene, name)
            if keys:
                lo, hi = int(keys[0]), int(keys[-1])
        step = max(int(p.get("motion_path_step", 1)), 1)
        got: list[int] = []
        pts = []
        for f in sorted(frames):
            if not lo <= f <= hi or (f - lo) % step:
                continue
            hit = self.at.get((name, f))
            if hit is None or hit[0] is not frames[f]:
                b = frame_of(scene, frames[f], name)
                hit = self.at[(name, f)] = (frames[f], None if b is None else b[0])
            if hit[1] is not None:
                got.append(f)
                pts.append(hit[1])
        return got, np.asarray(pts, float).reshape(-1, 3)

    def lines(self, scene, frames: dict, now: int, unseen=()) -> list[tuple]:
        """As :func:`marks`: the way already gone, the way still to go, and a tick at every frame."""
        out: list[tuple] = []
        if scene is None or not frames:
            return out
        for name, p in props(scene).items():
            if not p.get("motion_path") or name in unseen:
                continue
            at, pts = self.points(scene, frames, name, p)
            if len(pts) < 2:
                continue
            seg = np.repeat(pts, 2, 0)[1:-1]
            k = 2 * int(np.clip(np.searchsorted(at, now), 0, len(pts) - 1))
            out += [(s, tone, a, False) for s, tone, a in ((seg[:k], "active", 0.45), (seg[k:], "active", 0.95)) if len(s)]
            r = 0.02 * float(np.linalg.norm(np.ptp(pts, 0))) or 0.01
            tick = np.array([[-r / 2, 0, 0], [r / 2, 0, 0], [0, -r / 2, 0], [0, r / 2, 0], [0, 0, -r / 2], [0, 0, r / 2]])
            out.append(((pts[:, None] + tick).reshape(-1, 3), "text.dim", 0.9, False))
        return out


__all__ = ["Paths", "bounds_lines", "colour_of", "edges", "empty_lines", "frame_of", "hidden", "in_front", "labels", "locked", "loose", "marks", "solid", "surface", "undrawn"]
