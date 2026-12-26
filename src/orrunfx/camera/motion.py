# SPDX-License-Identifier: GPL-3.0-or-later
"""Where the scene's objects are on every frame, for a camera that follows, focuses on or shakes with them.

Simulated objects are written down as their frames are cooked (``note``, from each frame's snapshot); a frame that isn't
cooked yet holds the last one before it, or where the object starts. Characters and boxes moved by keys are read from
their keys, so they need no simulation. Nothing here changes a simulation."""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

GRAVITY = 9.81
TURN = "\0turn"  # ends the name under which a rigid box's turn is kept
JUMP = 0.6  # m/s of speed changed within a frame that gravity doesn't explain: something was hit


@dataclass(frozen=True)
class Event:
    """Something that shakes the ground or the air."""

    frame: float
    place: tuple[float, float, float]
    size: float  # 1 = a 100 kg thing stopped from 10 m/s
    kind: str  # hit | step | blast | set


class Motion:
    """The centres of simulated things by frame."""

    def __init__(self, scene=None):
        self.names = _names(scene)
        self.frames: dict[int, dict] = {}
        self.version = 0
        self.lock = threading.Lock()

    def clear(self) -> None:
        with self.lock:
            self.frames.clear()
            self.version += 1

    def note(self, scene, snap) -> None:
        """Write down one cooked frame. A frame that comes out different from before drops the later ones: they belong to the
        run before the edit."""
        f, row = int(snap.frame), centres(scene, snap)
        with self.lock:
            names = _names(scene)
            if names != self.names:
                self.frames.clear()
                self.names = names
            old = self.frames.get(f)
            if old is not None and _same(old, row):
                return
            if old is not None:
                for k in [k for k in self.frames if k > f]:
                    del self.frames[k]
            self.frames[f] = row
            self.version += 1

    def at(self, name: str, frame: float):
        """(3,) the object's centre, or None when no cooked frame has it."""
        known = [f for f, row in list(self.frames.items()) if name in row]
        if not known:
            return None
        before = [f for f in known if f <= frame]
        a = max(before) if before else min(known)
        if a >= frame or a + 1 not in self.frames or name not in self.frames[a + 1]:
            return self.frames[a][name]
        t = frame - a
        return (1.0 - t) * self.frames[a][name] + t * self.frames[a + 1][name] if t < 1.0 else self.frames[a][name]

    def turn_at(self, name: str, frame: float):
        """(4,) how a rigid box is turned (x, y, z, w), or None when no cooked frame has it."""
        a = float(np.floor(frame))
        q, then = self.at(name + TURN, a), self.at(name + TURN, a + 1.0)
        if q is not None and then is not None and frame > a:  # between two frames the turn is small: the straight line, made unit length
            q = (1.0 - (frame - a)) * q + (frame - a) * (then if float(q @ then) >= 0.0 else -then)  # (q and -q are one turn)
        n = 0.0 if q is None else float(np.linalg.norm(q))
        return q / n if n > 1e-9 else None


def _names(scene) -> tuple:
    return tuple(scene.object_names()) if scene is not None else ()


def _same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)


def _middle(points) -> np.ndarray | None:
    p = np.asarray(points, np.float64).reshape(-1, np.asarray(points).shape[-1])[:, :3] if len(points) else np.zeros((0, 3))
    return p[:: max(1, len(p) // 4096)].mean(0) if len(p) else None


def centres(scene, snap) -> dict[str, np.ndarray]:
    """The centre of everything a frame's snapshot holds; ``"*"`` is every rigid body and broken piece, in order."""
    out: dict[str, np.ndarray] = {}

    def put(name, points):
        c = _middle(points) if points is not None else None
        if c is not None and np.isfinite(c).all():
            out[name] = c

    bodies = getattr(snap, "bodies", None)
    if bodies is not None and len(bodies):
        b = np.asarray(bodies, np.float64)[:, :3]
        out["*"] = b.copy()
        for i, box in enumerate(getattr(scene, "rigid_boxes", ())):
            if i < len(b):
                out[box.name] = b[i].copy()
                q = np.asarray(bodies[i], np.float64)[3:7]
                if len(q) == 4:  # one of the two ways to write it, so that neighbouring frames agree
                    out[box.name + TURN] = q * (np.sign(q[np.argmax(np.abs(q))]) or 1.0)
        breaks = [x for x in getattr(scene, "breakables", ()) if x.solver == "rigid"]
        first = sum(1 for x in getattr(scene, "rigid_boxes", ()) if x.solver == "rigid")
        if len(breaks) == 1 and len(b) > first:
            put(breaks[0].name, b[first:])
    if getattr(snap, "points", None) is not None and len(getattr(scene, "fluids", ())) == 1:
        put(scene.fluids[0].name, snap.points)
    for name, c in (getattr(snap, "characters", None) or {}).items():
        if c.get("mesh") is not None:
            put(name, c["mesh"]["points"])
    for group in ("mpm", "sheets", "seas"):
        for name, v in (getattr(snap, group, None) or {}).items():
            put(name, v[0])
    for name, c in (getattr(snap, "cloth", None) or {}).items():
        pts = c.get("points") if isinstance(c, dict) else None
        if pts is not None:
            put(name, pts)
    return out


# -- the record cameras read when their caller brings none -----------------------------------------------------------
_live: Motion | None = None


def use(m: Motion | None) -> None:
    """The record of the engine or window that is working now."""
    global _live
    _live = m


def of(scene) -> Motion | None:
    """The live record, when it is about this scene's objects."""
    m = _live
    return m if m is not None and m.names == _names(scene) else None


# -- one object at a time --------------------------------------------------------------------------------------------
def keyed(scene, name: str, frame: float):
    """Where an object that keys move is, or a joint of a character ("hero/head"); None for anything else."""
    fps = float(scene.settings.fps)
    whole, _, joint = name.partition("/")
    for c in getattr(scene, "characters", ()) or ():
        if c.name == whole:
            return _joint(c, joint, frame, fps)
    for b in getattr(scene, "animated_boxes", ()) or ():
        if b.name == name and b.keys:
            t = [k.time for k in b.keys]
            p = np.asarray([k.position for k in b.keys], float)
            return np.array([np.interp(frame / fps, t, p[:, k]) for k in range(3)])
    return None


def _joint(c, joint: str, frame: float, fps: float):
    from ..solvers.character import root_at

    base = np.asarray(c.position, float)
    r = root_at(c, frame / fps)
    middle = base + (np.asarray(r[:3], float) if r is not None else 0.0) + (0.0, 0.0, 1.0)
    if not joint:
        return middle
    try:
        from ..character import motion as CM

        lim = CM._limits(c)
        joints = list(lim.sk.joints)
        want = joint.lower()
        i = next((k for k, j in enumerate(joints) if j.lower() == want), None)
        if i is None:
            i = next((k for k, j in enumerate(joints) if want in j.lower()), None)
        if i is None:
            return middle
        tr = CM.sample(c, [frame * float(c.fps) / fps], lim)
        return np.asarray(tr.joints[0, i], float) + base
    except (ImportError, OSError, ValueError, KeyError):
        return middle


def start(scene, name: str):
    """Where an object is before anything moves."""
    for o in scene.objects():
        if o.name == name:
            for k in ("position", "center", "centre"):
                v = getattr(o, k, None)
                if v is not None:
                    return np.asarray(v, float)
            lo, hi = getattr(o, "lo", None), getattr(o, "hi", None)
            if lo is not None and hi is not None:
                return 0.5 * (np.asarray(lo, float) + np.asarray(hi, float))
            pts = getattr(o, "points", None)
            if pts:
                return _middle(pts)
            return np.zeros(3)
    return None


def places(scene, name: str, frames, motion: Motion | None = None) -> np.ndarray | None:
    """(N, 3) where ``name`` is at each of ``frames``; None when the scene has no such object."""
    whole = name.partition("/")[0]
    if not name or whole not in _names(scene):
        return None
    out = np.zeros((len(frames), 3))
    spare = start(scene, whole)
    from ..core import attach as AT

    hangs = whole == name and whole in AT.carried_names(getattr(scene, "graph", None))
    for i, f in enumerate(frames):
        p = motion.at(name, f) if motion is not None and "/" not in name else None
        if p is None and hangs:
            at = AT.Places(scene.graph, scene, float(f), motion).place(whole)
            p = None if at is None else at[:3, 3]
        if p is None:
            p = keyed(scene, name, float(f))
        out[i] = p if p is not None else spare
    return out


# -- what shakes a camera ---------------------------------------------------------------------------------------------
def hits(scene, motion: Motion | None) -> list[Event]:
    """Blows between rigid things, from how their speed jumps between cooked frames."""
    if motion is None:
        return []
    fps = float(scene.settings.fps)
    frames = dict(motion.frames)
    boxes = [8.0 * float(np.prod(b.half_extents)) * float(b.density) for b in getattr(scene, "rigid_boxes", ())]
    down = np.array([0.0, 0.0, -GRAVITY / fps])
    out = []
    for f in sorted(frames):
        rows = [frames.get(k, {}).get("*") for k in (f - 1, f, f + 1)]
        if any(r is None for r in rows) or len({len(r) for r in rows if r is not None}) != 1:
            continue
        a, b, c = (np.asarray(r) for r in rows)
        before, after = (b - a) * fps, (c - b) * fps
        jump = np.linalg.norm(after - before - down, axis=1)
        jump = np.minimum(jump, np.linalg.norm(after - before, axis=1))  # lying still and falling freely are no blows
        spare = float(np.mean(boxes)) if boxes else 20.0
        for i in np.flatnonzero(jump > JUMP):
            mass = boxes[i] if i < len(boxes) else spare
            size = mass * float(jump[i]) / 1000.0
            if size > 1e-3:
                out.append(Event(float(f), (float(b[i, 0]), float(b[i, 1]), float(b[i, 2])), size, "hit"))
    return out


def steps(scene) -> list[Event]:
    """Every foot that comes down, from the characters' keys."""
    out = []
    fps = float(scene.settings.fps)
    for c in getattr(scene, "characters", ()) or ():
        if len(c.keys) < 2:
            continue
        try:
            from ..character import motion as CM
    
            lim = CM._limits(c)
            tr = CM.sample(c, CM.whole_frames(c), lim)
            down = CM.contacts_of(c, lim, tr)
            for joint, on in down.items():
                i = list(lim.sk.joints).index(joint)
                for k in (np.flatnonzero(on[1:] & ~on[:-1]) + 1).tolist():
                    fall = max(0.0, float(tr.joints[k - 1, i, 2] - tr.joints[k, i, 2]) * tr.fps)
                    p = tr.joints[k, i] + np.asarray(c.position, float)
                    out.append(Event(float(tr.frames[k]) * fps / tr.fps, (float(p[0]), float(p[1]), float(p[2])),
                                     0.07 * (0.5 + fall), "step"))
        except (ImportError, OSError, ValueError, KeyError):
            continue
    return out


def blasts(scene) -> list[Event]:
    """Bursts of burning gas: a source with fuel or great heat that starts during the shot, or is over within a second."""
    fps = float(scene.settings.fps)
    out = []
    for g in getattr(scene, "gas_sources", ()) or ():
        short = 0 <= g.end - g.start <= fps
        if (g.fuel <= 0.0 and g.temperature < 800.0) or not (short or g.start > 0):
            continue
        r = float(np.mean(g.size))
        c = tuple(float(x) for x in g.center)
        out.append(Event(float(g.start), (c[0], c[1], c[2]), 4.0 * r ** 1.5 * (1.0 + max(0.0, float(g.fuel))), "blast"))
    return out
