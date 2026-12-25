# SPDX-License-Identifier: GPL-3.0-or-later
"""A camera's nodes as a path: one camera a frame, from the first frame of the shot on (docs/CAMERAS.md "How it is solved").

The whole shot is solved once and kept, so any frame costs nothing after the first and comes out the same whichever is asked
for first. A path is a pure function of the camera's nodes, their keys, the picture's shape and where the objects are."""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from ..core.nodegraph import GraphError
from . import motion as M
from . import optics as O
from . import rigs as R

FIRST = -1  # motion blur of frame 0 looks one frame back
BLOCK = 48  # frames solved at a time
KEPT = 24
NATURAL = math.radians(26.99)  # the vertical angle of 50 mm on full frame: what the recorded shakes look right at
OUTPUT = "camera_output"


@dataclass
class Path:
    eye: np.ndarray
    turn: np.ndarray  # (N, 3, 3) right, up, back
    dist: np.ndarray  # to the point it looks at
    fov: np.ndarray  # vertical, degrees
    lens: list[dict]  # by frame (one, when it never changes)
    size: tuple[int, int] | None = None
    notes: list[str] = field(default_factory=list)

    def at(self, frame: float) -> dict:
        x = float(np.clip(frame - FIRST, 0.0, len(self.eye) - 1.0))
        i = min(int(x), len(self.eye) - 1)
        j, t = min(i + 1, len(self.eye) - 1), x - i
        eye, m = self.eye[i], self.turn[i]
        fov, dist, lens = self.fov[i], self.dist[i], self.lens[min(i, len(self.lens) - 1)]
        if t > 1e-9:
            eye = (1.0 - t) * eye + t * self.eye[j]
            back, up = ((1.0 - t) * m[:, k] + t * self.turn[j][:, k] for k in (2, 1))
            back = R.unit(back)
            right = R.unit(np.cross(up, back))
            m = np.stack([right, np.cross(back, right), back], 1)
            fov, dist = (1.0 - t) * fov + t * self.fov[j], (1.0 - t) * dist + t * self.dist[j]
            other = self.lens[min(j, len(self.lens) - 1)]
            if other is not lens:
                lens = {k: (1.0 - t) * v + t * other[k] if isinstance(v, float) and isinstance(other.get(k), float) else v for k, v in lens.items()}
        out = {"eye": [float(v) for v in eye], "target": [float(v) for v in eye - dist * m[:, 2]], "up": [float(v) for v in m[:, 1]],
               "fov": float(np.clip(fov, 1.0, 170.0))}
        if lens:
            out["lens"] = dict(lens)
        if self.size:
            out["size"] = list(self.size)
        return out


_kept: OrderedDict[str, Path] = OrderedDict()
_lock = threading.RLock()


def cameras(scene) -> dict[str, dict]:
    """The scene's Camera nodes that have something wired in: id -> settings, in the order of their names."""
    g = getattr(scene, "graph", None) or {}
    wired = {e["to"] for e in g.get("links", ())}
    got = {k: v["params"] for k, v in g.get("nodes", {}).items()
           if v.get("type") == OUTPUT and k in wired and not v.get("flags", {}).get("bypass")}
    return dict(sorted(got.items(), key=lambda kv: (kv[1].get("name", ""), kv[0])))


def _upstream(g: dict, node: str) -> dict:
    """The part of a graph a node hangs off."""
    into: dict[str, list] = {}
    for e in g.get("links", ()):
        into.setdefault(e["to"], []).append(e)
    seen, todo = {node}, [node]
    links = []
    while todo:
        for e in into.get(todo.pop(), ()):
            links.append(e)
            if e["from"] not in seen:
                seen.add(e["from"])
                todo.append(e["from"])
    return {**{k: v for k, v in g.items() if k not in ("nodes", "links", "view", "display")},
            "nodes": {k: g["nodes"][k] for k in seen if k in g["nodes"]}, "links": links}


def path(scene, node: str, upto: float, motion: M.Motion | None = None) -> Path:
    """The solved path of the Camera node ``node``, at least to frame ``upto``. GraphError when its nodes can't work."""
    motion = motion if motion is not None else M.of(scene)
    part = _upstream(scene.graph, node)
    if node not in part["nodes"]:  # deleted by an edit on the engine's thread since the caller listed the cameras
        raise GraphError(f"no camera {node!r}: it was deleted")
    p = part["nodes"][node]["params"]
    own = bool(p.get("width") and p.get("height"))  # a picture size of its own
    w, h = (int(p["width"]), int(p["height"])) if own else (scene.render.width, scene.render.height)
    aspect = w * float((getattr(scene.render, "options", None) or {}).get("pixel_aspect", 1.0)) / max(1, h)
    fps = float(scene.settings.fps)
    n = BLOCK * (int(max(upto - FIRST, 0.0) + 2) // BLOCK + 1)
    looks = _looks_at_objects(part)
    where = (motion.version, id(motion)) if motion is not None and looks else None
    still = _keys_of_objects(scene) if looks else None
    blob = json.dumps([{k: {a: b for a, b in v.items() if a not in ("pos", "label", "comment", "color", "collapsed")} for k, v in part["nodes"].items()},
                       part["links"], aspect, fps, where, still, w, h], sort_keys=True, default=str)  # fmt: skip
    key = hashlib.sha1(blob.encode()).hexdigest()
    with _lock:
        got = _kept.get(key)
        if got is not None and len(got.eye) >= n:
            _kept.move_to_end(key)
            return got
        got = _solve(scene, part, node, n, aspect, fps, motion)
        if own:
            got.size = (w, h)
        _kept[key] = got
        while len(_kept) > KEPT:
            _kept.popitem(last=False)
        return got


def needs_motion(scene) -> bool:
    """Whether a camera of the scene looks at what is simulated."""
    g = getattr(scene, "graph", None)
    return bool(g) and any(v.get("type") == OUTPUT for v in g["nodes"].values()) and _looks_at_objects(g)


def _looks_at_objects(part: dict) -> bool:
    for v in part["nodes"].values():
        p = v.get("params", {})
        if v["type"] == "camera_impact" or p.get("follow") or (v["type"] == "camera_focus" and (p.get("object") or p.get("to_object"))):
            return True
    return False


def _keys_of_objects(scene) -> str:
    d = [vars(o) for o in (*scene.objects(), *getattr(scene, "characters", ()))]
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=lambda v: vars(v) if hasattr(v, "__dict__") else str(v)).encode()).hexdigest()


def _solve(scene, part: dict, node: str, n: int, aspect: float, fps: float, motion) -> Path:
    from ..core.nodegraph import Graph

    frames = np.arange(n, dtype=float) + FIRST
    g = Graph(part)
    cache: dict = {}
    moving = any(g.time_dependent(k) for k in part["nodes"])
    chains = [g.values_of(node, cache, float(f), fps)["camera"].stages for f in (frames if moving else frames[:1])]
    s = _Shot(scene, frames, aspect, fps, motion, chains)
    for i, stage in enumerate(chains[0]):
        getattr(s, "_" + stage.kind)(i, stage)
    return s.finish()


class _Shot:
    """The shot as it goes through the chain: where the camera is, what it looks at and what is added on top."""

    def __init__(self, scene, frames, aspect, fps, motion, chains):
        self.scene, self.frames, self.aspect, self.fps, self.motion, self.chains = scene, frames, aspect, fps, motion, chains
        n = len(frames)
        self.eye, self.target, self.roll = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n)
        self.free = np.zeros(n, bool)  # looks by angles: what it looks at moves along with it
        self.zoom = np.ones(n)
        self.jolt = np.zeros((n, 6))
        self.notes: list[str] = []
        self.focus_stage: int | None = None
        self.rack: list[tuple[np.ndarray, np.ndarray]] = []
        for i, st in enumerate(chains[0]):  # moves that zoom count for the operator wherever they are in the chain
            if st.kind == "move" and st.p["move"] in ("zoom", "dolly zoom"):
                self.zoom = self.zoom * np.power(self.a(i, "amount"), self._share(i))
        self.lenses = [self._lens_of(c) for c in chains]

    def a(self, i: int, name: str) -> np.ndarray:
        """A setting of stage ``i`` over the shot."""
        n = len(self.frames)
        if len(self.chains) == 1:
            v = np.asarray(self.chains[0][i].p[name], float)
            return np.broadcast_to(v, (n, *v.shape)).copy()
        return np.asarray([c[i].p[name] for c in self.chains], float)

    @staticmethod
    def _lens_of(chain) -> dict:
        out: dict = {}
        for st in chain:
            out.update({k: v for k, v in st.p.items() if k in O.SPECS} if st.kind in ("body", "lens", "focus", "stereo") else {})
        return out

    def _share(self, i: int, kind: str | None = None) -> np.ndarray:
        start, length = self.a(i, "start"), self.a(i, "length")
        x = np.where(length > 0.0, (self.frames - start) / np.maximum(length, 1e-9), (self.frames >= start).astype(float))
        return R.ease(x, kind or self.chains[0][i].p["ease"])

    def fov(self, focus=None) -> np.ndarray:
        """Vertical, in radians."""
        n = len(self.frames)
        out = np.empty(n)
        for k in range(n):
            le = self.lenses[min(k, len(self.lenses) - 1)]
            out[k] = O.vertical_fov(le, self.aspect, 0.0 if focus is None else float(focus[k]))
            if len(self.lenses) == 1 and (focus is None or not le.get("breathing")):
                out[:] = out[0]
                break
        t = np.tan(0.5 * np.radians(out)) / self.zoom
        return 2.0 * np.arctan(t)

    def places(self, name: str) -> np.ndarray | None:
        name = name.strip()
        if not name:
            return None
        got = M.places(self.scene, name, self.frames, self.motion)
        if got is None:
            self.notes.append(f"there is no object {name!r} for the camera to follow")
        return got

    # -- the nodes ----------------------------------------------------------------------------------------------
    def _body(self, i, st):
        self.eye, self.target = self.a(i, "position"), self.a(i, "target")
        self.roll = np.radians(self.a(i, "roll"))
        if st.p["aim"] == "by angles":
            pan, tilt, roll = np.radians(self.a(i, "angles")).T
            tilt = np.clip(tilt, -0.5 * math.pi + 1e-4, 0.5 * math.pi - 1e-4)
            d = np.stack([-np.sin(pan) * np.cos(tilt), np.cos(pan) * np.cos(tilt), np.sin(tilt)], 1)
            self.target, self.roll = self.eye + 5.0 * d, self.roll + roll
            self.free[:] = True
        same = np.linalg.norm(self.target - self.eye, axis=1) < 1e-6
        self.target[same] = self.eye[same] + (0.0, 1.0, 0.0)

    def _lens(self, i, st):
        pass

    def _stereo(self, i, st):
        pass

    def _focus(self, i, st):
        self.focus_stage = i

    def _move(self, i, st):
        kind = st.p["move"]
        amount = self.a(i, "amount")
        share = R.smooth(self._share(i, "smooth")) if kind == "whip pan" else self._share(i)
        x = amount * share
        d = self.target - self.eye
        dist = np.linalg.norm(d, axis=1)
        ahead = d / dist[:, None]
        if kind == "push in":
            self.eye = self.eye + ahead * x[:, None]
            self.target = self.eye + ahead * np.where(self.free, dist, np.maximum(dist - x, 0.5))[:, None]
        elif kind in ("truck", "pedestal"):
            side = R.frame(self.eye, self.target, np.zeros(len(x)))[:, :, 0] if kind == "truck" else np.array([[0.0, 0.0, 1.0]])
            step = side * x[:, None]
            self.eye, self.target = self.eye + step, self.target + step
        elif kind in ("pan", "whip pan"):
            self.target = self.eye + _about_z(d, -np.radians(x))
        elif kind == "tilt":
            flat = np.linalg.norm(d[:, :2], axis=1)
            t = np.clip(np.arctan2(d[:, 2], flat) + np.radians(x), -1.5700, 1.5700)
            way = d[:, :2] / np.maximum(flat, 1e-9)[:, None]
            self.target = self.eye + dist[:, None] * np.column_stack([way * np.cos(t)[:, None], np.sin(t)])
        elif kind == "roll":
            self.roll = self.roll + np.radians(x)
        elif kind == "orbit":
            self.eye = self.target + _about_z(-d, np.radians(x))
        elif kind == "rise and look down":
            self.eye = self.eye + np.array([0.0, 0.0, 1.0]) * x[:, None]
        elif kind == "dolly zoom":  # the lens grows by k and the camera backs off by k: what it looks at keeps its size
            self.eye = self.target - d * np.power(amount, share)[:, None]
        elif kind == "rack focus":
            self.rack.append((amount, share))

    def _rig(self, i, st):
        p, kind = st.p, st.p["rig"]
        n = len(self.frames)
        eye, target = self.eye.copy(), self.target.copy()
        seen = self.places(p["follow"])
        if seen is not None:
            if p["turn"]:
                turn = self._heading(seen)
                eye, target = seen + _about_z(eye - seen[0], turn), seen + _about_z(target - seen[0], turn)
            else:
                eye, target = eye + (seen - seen[0]), target + (seen - seen[0])
        way = None
        if kind == "dolly" and st.track is not None:
            eye, way = _along(st.track, self.a(i, "along"))
        elif kind == "crane":
            arm, swing, lift = self.a(i, "arm"), np.radians(self.a(i, "swing")), np.radians(self.a(i, "lift"))
            eye = eye + arm[:, None] * np.stack([np.sin(swing) * np.cos(lift), np.cos(swing) * np.cos(lift), np.sin(lift)], 1)
        eye = eye + self.a(i, "offset")
        if way is not None and p["look_ahead"]:
            target = eye + 5.0 * way
        elif self.free[0]:  # looks by angles: goes where the camera goes, without turning
            target = target + (eye - self.eye) if seen is None else eye + (target - eye if p["turn"] else self.target - self.eye)
        want = eye
        from .nodes import WEIGHTS

        weight = np.full(n, WEIGHTS[kind]) if p["own_weight"] else self.a(i, "weight")
        if (weight > 0.0).any():
            eye = R.spring(eye, weight, self.a(i, "damping"), self.fps)
            if self.free[0]:
                target = target + (eye - want)
        if kind == "drone" and (self.a(i, "bank") > 0.0).any():
            v = np.gradient(eye, axis=0) * self.fps
            push = np.vstack([np.zeros(3), np.diff(v, axis=0) * self.fps])
            side = R.frame(eye, target, np.zeros(n))[:, :, 0]
            lean = np.arctan((push * side).sum(1) / M.GRAVITY)
            self.roll = self.roll - self.a(i, "bank") * R.spring(lean[:, None], np.full(n, 0.5), np.ones(n), self.fps)[:, 0]
        if p["limit"]:
            low, high = self.a(i, "low"), self.a(i, "high")
            eye = np.clip(eye, np.minimum(low, high), np.maximum(low, high))
        self.eye, self.target = eye, target

    def _heading(self, seen) -> np.ndarray:
        """How far the way ``seen`` goes has turned since the start (radians about z); still things keep their heading."""
        step = np.vstack([np.zeros(2), np.diff(seen[:, :2], axis=0)])
        speed = np.linalg.norm(step, axis=1) * self.fps
        a = np.arctan2(step[:, 1], step[:, 0])
        going = np.flatnonzero(speed > 0.05)
        if not len(going):
            return np.zeros(len(seen))
        for k in range(len(a)):
            if speed[k] <= 0.05:
                a[k] = a[k - 1] if k and k > going[0] else a[going[0]]
        a = np.unwrap(a)
        return R.spring((a - a[0])[:, None], np.full(len(a), 0.3), np.ones(len(a)), self.fps)[:, 0]

    def _operator(self, i, st):
        seen = self.places(st.p["follow"])
        seen = self.a(i, "point") if seen is None else seen
        seen = seen + np.array([0.0, 0.0, 1.0]) * self.a(i, "height")[:, None]
        p = {k: self.a(i, k) for k in ("delay", "speed", "overshoot", "at_x", "at_y", "dead", "lead", "amount")}
        self.target = R.operate(self.eye, self.target, seen, self.fov(), self.aspect, p, self.fps)

    def _shake(self, i, st):
        speed = self.a(i, "speed")
        t = np.concatenate([[0.0], np.cumsum(speed[1:])]) / self.fps
        a = R.shake(st.p["shake"], t, int(st.p["seed"]))
        self._add(i, a, st, self.a(i, "strength"))

    def _add(self, i, a, st, strength):
        turn = strength.copy()
        if st.kind == "shake":
            if st.p["lens_aware"]:
                turn = turn * np.tan(0.5 * self.fov()) / math.tan(0.5 * NATURAL)
            self.jolt[:, :3] += a[:, :3] * (strength * self.a(i, "move") * self.a(i, "scale"))[:, None]
            self.jolt[:, 3:] += a[:, 3:] * (turn * self.a(i, "turn"))[:, None]
        else:
            self.jolt += a * strength[:, None]

    def _impact(self, i, st):
        from .nodes import blows

        p = st.p
        events: list[M.Event] = []
        if p["hits"]:
            events += M.hits(self.scene, self.motion)
        if p["steps"]:
            events += M.steps(self.scene)
        if p["blasts"]:
            events += M.blasts(self.scene)
        n, total = len(self.frames), {}
        now = {k: self.a(i, k) for k in ("smallest", "sound_speed", "reach", "hold", "most")}  # each as it is when the blow falls

        def when(frame) -> int:
            return int(np.clip(round(frame - FIRST), 0, n - 1))

        events = [e for e in events if e.size >= now["smallest"][when(e.frame)]]
        x, y, z = (float(v) for v in p["place"])
        events += [M.Event(f, (x, y, z), size, "set") for f, size in blows(p["frames"])]
        for e in events:
            k = when(e.frame)
            far = float(np.linalg.norm(self.eye[k] - e.place))
            late = far / now["sound_speed"][k] if now["sound_speed"][k] > 0.0 else 0.0
            at = int(round(e.frame - FIRST + late * self.fps))
            if 0 <= at < n:
                total[at] = total.get(at, 0.0) + e.size * 0.25 ** (far / now["reach"][k])  # energies add up
        a = np.zeros((n, 6))
        for at, energy in sorted(total.items()):
            hold = float(now["hold"][at])
            t = np.arange(min(int(math.ceil(2.0 * hold * self.fps)), n - at)) / self.fps
            a[at : at + len(t)] += min(math.sqrt(energy), float(now["most"][at])) * R.thump(t / hold, [int(p["seed"]), at])
        self._add(i, a, st, self.a(i, "strength"))

    # -- the end ------------------------------------------------------------------------------------------------
    def finish(self) -> Path:
        n = len(self.frames)
        m = R.frame(self.eye, self.target, self.roll)
        dist = np.linalg.norm(self.target - self.eye, axis=1)
        eye = self.eye
        if self.jolt.any():
            eye = eye + np.einsum("nij,nj->ni", m, self.jolt[:, :3])
            m = m @ R.euler(self.jolt[:, 3:])
        focus = self._focus_distances(eye, m, dist)
        fov = np.degrees(self.fov(focus))
        out = []
        alone = len(self.lenses) == 1 and np.ptp(focus) < 1e-9 and np.ptp(self.zoom) < 1e-12
        for k in range(1 if alone else n):
            le = dict(self.lenses[min(k, len(self.lenses) - 1)])
            if self.zoom[k] != 1.0:
                le["focal"], le["lens_unit"] = float(O.focal_of(le, self.aspect) * self.zoom[k]), "millimetres"
            if le.get("fstop", 0.0) > 0.0:
                le["focus"] = float(focus[k])
            slim = O.slim(le)
            if not alone:  # frames between two are mixed from both, so both name the same settings
                slim.update({key: le[key] for key in ("focus", "fstop", "focal") if key in le})
            out.append(slim)
        return Path(eye, m, dist, fov, out, None, list(dict.fromkeys(self.notes)))

    def _focus_distances(self, eye, m, dist) -> np.ndarray:
        i = self.focus_stage
        depth = -m[:, :, 2]
        if i is None:
            d = dist.copy()
        else:
            p = self.chains[0][i].p
            d = self._focus_on(i, p["on"], p["object"], "point", "focus", eye, depth, dist)
            if p["pull"]:
                b = self._focus_on(i, p["to_on"], p["to_object"], "to_point", "to_distance", eye, depth, dist)
                s = self._share(i)
                d = 1.0 / ((1.0 - s) / d + s / b)  # as a lens's focus ring turns
            d = R.later(d[:, None], self.a(i, "delay"), self.fps)[:, 0]
        for amount, s in self.rack:
            d = 1.0 / ((1.0 - s) / d + s / np.maximum(amount, 1e-3))
        return np.maximum(d, 1e-3)

    def _focus_on(self, i, on, name, point, distance, eye, depth, dist) -> np.ndarray:
        seen = self.places(name) if on == "object" else self.a(i, point) if on == "point" else None
        if seen is None:
            set_ = self.a(i, distance)
            return np.where(set_ > 0.0, set_, dist)
        return np.maximum(((seen - eye) * depth).sum(1) - self.a(i, "nearer"), 0.01)


def _about_z(v, a) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]], 1)


def _along(line: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points and directions along a curve by share of its length."""
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-12])
    line = line[keep]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    if s[-1] <= 0.0:
        return np.repeat(line[:1], len(at), 0), np.repeat([[0.0, 1.0, 0.0]], len(at), 0)

    def place(x):
        return np.stack([np.interp(np.clip(x, 0.0, 1.0) * s[-1], s, line[:, k]) for k in range(3)], 1)

    e = 0.01
    return place(at), R.unit(place(np.minimum(at + e, 1.0)) - place(np.maximum(at - e, 0.0)))


def forget() -> None:
    with _lock:
        _kept.clear()
