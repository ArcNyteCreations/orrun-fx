# SPDX-License-Identifier: GPL-3.0-or-later
"""Objects that move with another one (docs/ATTACH.md): a cup with a hand, a lamp with a cart.

What an object hangs on is in its small settings (scene/object_props.py ``parent...``). At a frame it is drawn at
``F @ own place`` with ``F = place of the parent @ offset``; the offset is taken when it is attached, so it stays where it is.
``parent_later`` changes that from given frames on (let go, handed on). Every place that cooks the graph for a picture asks
:func:`placed` for it, which puts one more transform under the end of each attached shape; a simulation gets the same paths as
keys (:func:`for_sim`). Matrices are 4x4, for column vectors."""

from __future__ import annotations

import math
from collections.abc import Iterable
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from . import constraints as CN
from . import scene_objects as SO

KEYS = ("parent", "parent_type", "parent_part", "parent_takes", "parent_inverse", "parent_later")
MOVER = {"field": ("field_transform", "field"), "geometry": ("transform_geometry", "geometry")}
OWN = "::own"  # the end of an attached shape, before it is carried
LIGHT = "light:"  # a lamp's settings are kept under this and its name
EYE = np.eye(4)
_solving: ContextVar[frozenset] = ContextVar("the cameras being placed", default=frozenset())
AXES = "xyz"


@dataclass(frozen=True)
class Stage:
    """What an object hangs on from ``frame`` on."""

    frame: float  # -inf: from the start
    parent: str  # "": nothing, it stays where ``offset`` puts it
    type: str = "OBJECT"
    part: str = ""
    takes: tuple[bool, bool, bool] = (True, True, True)
    offset: tuple[float, ...] = ()

    @property
    def matrix(self) -> np.ndarray:
        return np.array(self.offset, float).reshape(4, 4) if self.offset else EYE


def _stage(d: dict, frame: float) -> Stage:
    return Stage(frame, d.get("parent", ""), d.get("parent_type", "OBJECT"), d.get("parent_part", ""),
                 tuple(d.get("parent_takes", (True, True, True))), tuple(d.get("parent_inverse", ())))


def stages(p: dict | None) -> list[Stage]:
    """An object's stages in the order of time, from its settings; [] when it was never attached."""
    if not p or not (p.get("parent") or p.get("parent_later") or p.get("parent_inverse")):
        return []
    return [_stage(p, -math.inf), *(_stage(r, float(r["frame"])) for r in p.get("parent_later", ()))]


def attached(data: dict | None) -> dict[str, list[Stage]]:
    """Every object that hangs on another one at some frame."""
    return {k: s for k, p in ((data or {}).get("props") or {}).items() if (s := stages(p))}


def parents_of(data: dict | None, name: str) -> list[str]:
    """What an object hangs on at any frame, in order."""
    return list(dict.fromkeys(s.parent for s in stages(((data or {}).get("props") or {}).get(name)) if s.parent))


def carried_names(data: dict | None) -> list[str]:
    """Every object that is not drawn at its own place: it hangs on something, or has constraints."""
    return [k for k in (data or {}).get("props") or {} if CN.working(data, k) or stages(((data or {}).get("props") or {})[k])]


def needs(data: dict | None, name: str) -> list[str]:
    """What says where an object is: what it hangs on, and what its constraints look at."""
    return list(dict.fromkeys([*parents_of(data, name), *CN.targets(data, name)]))


def parent_at(data: dict | None, name: str, frame: float = 0.0) -> Stage | None:
    """What an object hangs on at a frame, or None."""
    now = _at(stages(((data or {}).get("props") or {}).get(name)), frame)
    return now if now is not None and now.parent else None


def _at(st: list[Stage], frame: float) -> Stage | None:
    return next((s for s in reversed(st) if s.frame <= frame + 1e-6), None)


def children(data: dict | None, name: str, deep: bool = False) -> list[str]:
    """The objects that hang on ``name`` at any frame (``deep``: and theirs), without itself."""
    kids = {k: {s.parent for s in st if s.parent} for k, st in attached(data).items()}
    out: list[str] = []
    todo = [name]
    while todo:
        now = todo.pop(0)
        for k, on in kids.items():
            if now in on and k not in out and k != name:
                out.append(k)
                if deep:
                    todo.append(k)
    return out


def loops(data: dict | None, name: str, to: str) -> bool:
    """Whether hanging ``name`` on ``to``, or aiming it there, would make a loop."""
    todo, seen = [to], set()  # a cable hangs on what holds its ends (placing_nodes), and that on its own parents
    while todo:
        k = todo.pop()
        if k == name:
            return True
        if k not in seen:
            seen.add(k)
            todo += [*needs(data, k), *cable_ends(data, k)]
    return False


def cable_ends(data: dict | None, name: str) -> list[str]:
    end = SO.end_of(data, name) if data else None
    n = data["nodes"][base_of(data, end)] if data and end else {}
    return [n["params"][on] for on in ("start_on", "end_on") if n["params"].get(on)] if n.get("type") == "hanging_cable" else []


# -- matrices ----------------------------------------------------------------------------------------------------------
def rigid(place, turn=None) -> np.ndarray:
    M = np.eye(4)
    if turn is not None:
        M[:3, :3] = turn
    M[:3, 3] = place
    return M


def split(M: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """(place, turn, even scale) nearest to ``M``: what a rigid thing or a field takes of it."""
    A = M[:3, :3]
    k = abs(float(np.linalg.det(A))) ** (1.0 / 3.0)
    if k < 1e-9:
        return M[:3, 3].copy(), np.eye(3), 1.0
    U, _, Vt = np.linalg.svd(A / k)
    R = U @ Vt
    if np.linalg.det(R) < 0.0:
        R = U @ np.diag([1.0, 1.0, -1.0]) @ Vt
    return M[:3, 3].copy(), R, k


def _taking(M: np.ndarray, takes: tuple[bool, bool, bool]) -> np.ndarray:
    """Only the place, turn and scale of ``M`` that are asked for."""
    if all(takes):
        return M
    A = M[:3, :3]
    size = np.linalg.norm(A, axis=0)
    size = np.where(size < 1e-12, 1.0, size)
    if np.linalg.det(A) < 0.0:
        size = size * [1.0, 1.0, -1.0]
    R = split(M)[1] if takes[1] else np.eye(3)
    return rigid(M[:3, 3] if takes[0] else np.zeros(3), R * (size if takes[2] else 1.0))


def euler_matrix(deg) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_euler("xyz", np.asarray(deg, float), degrees=True).as_matrix()


def quat_matrix(q) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_quat(np.asarray(q, float)).as_matrix()


# -- a shape's own place ---------------------------------------------------------------------------------------------------
def base_of(data: dict, node: str) -> str:
    """The shape an object's chain starts from: back along each step's first input."""
    return chain(data, node)[-1]


def placing(data: dict, node: str) -> list[str]:
    """What says where a shape is: its transform and Move steps, the last one first, and the shape it starts from."""
    *steps, base = chain(data, node)
    return _movers(data, steps) + [base]


def _movers(data: dict, steps: list[str]) -> list[str]:
    """The transform and Move steps among ``steps``, without those switched off."""
    from .move_nodes import TYPES

    movers = {t for t, _ in MOVER.values()} | set(TYPES.values())
    return [k for k in steps if data["nodes"][k]["type"] in movers and not data["nodes"][k].get("flags", {}).get("bypass")]


def starts(data: dict, nodes) -> dict[str, str]:
    """{node: the type of the shape its chain starts from} of many nodes: the wires are gone through once."""
    into: dict[str, list[dict]] = {}
    for e in data["links"]:
        into.setdefault(e["to"], []).append(e)
    return {n: data["nodes"][chain(data, n, into)[-1]]["type"] for n in nodes}


def chain(data: dict, node: str, into: dict[str, list[dict]] | None = None) -> list[str]:
    """``node`` and the steps before it, back along each step's first input to the shape it starts from. ``into``: the wires by
    the node they go to, for who asks about many."""
    from . import nodegraph as G

    seen, out = {node}, [node]
    while True:
        t = G.type_for(data["nodes"][node])
        if t.name == SO.HANG:  # it is placed as itself; the cable it reads is another object
            return out
        order = {s.name: i for i, s in enumerate(t.inputs)}
        wires = sorted((order.get(e["in"], 99), e["from"]) for e in (data["links"] if into is None else into.get(node, ())) if e["to"] == node)
        if not wires or wires[0][1] in seen:
            return out
        node = wires[0][1]
        seen.add(node)
        out.append(node)


def _channels(g, node: str, param: str, frame: float, fps: float) -> np.ndarray:
    v = g.nodes[node]["params"][param]
    if isinstance(v, (list, tuple)):
        return np.array([g.channel_value(node, f"{param}.{c}", frame, fps) for c in AXES])
    return np.array([g.channel_value(node, param, frame, fps)] * 3)


def own_place(data: dict, node: str, frame: float, fps: float) -> np.ndarray:
    """The frame of a shape that ends in ``node``, before anything carries it: its origin is the centre of the shape it starts
    from or the one that was set, its axes are turned and scaled as its transform and Move steps say."""
    from . import nodegraph as G

    g = G.Graph(data)
    *steps, base = placing(data, node)
    c = _channels(g, base, "center", frame, fps) if "center" in g.nodes[base]["params"] else np.zeros(3)
    M = _moved(g, steps, frame, fps)
    i = next((i for i, k in enumerate(steps) if g.nodes[k]["params"].get("applied")), None)
    if i is not None:  # its origin was set, in the space after that step (steps: the last one first)
        c = np.linalg.solve(_moved(g, steps[i:], frame, fps), [*_channels(g, steps[i], "origin", frame, fps), 1.0])[:3]
    return M @ rigid(c)


def moved_after(data: dict, node: str, end: str, frame: float, fps: float) -> np.ndarray:
    """What the transform and Move steps between ``node``, a part of an object, and the object's ``end`` do to it."""
    from . import nodegraph as G

    if node == end or node not in (inside := SO.upstream(data, end)):
        return np.eye(4)
    path = [node]
    while path[-1] != end:
        path.append(next(e["to"] for e in data["links"] if e["from"] == path[-1] and (e["to"] == end or e["to"] in inside)))
    return _moved(G.Graph(data), _movers(data, path[:0:-1]), frame, fps)


def _moved(g, steps: list[str], frame: float, fps: float) -> np.ndarray:
    """The transform and Move steps ``steps`` as one matrix, the last step first."""
    from . import move_nodes as M

    out = np.eye(4)
    for k in reversed(steps):
        if g.nodes[k]["type"] in M.TYPES.values():
            R, x = M.at(g.params_at(k, frame, fps), frame, fps)
            out = rigid(x, R) @ out
            continue
        t, r, s, piv = (_channels(g, k, p, frame, fps) for p in ("translate", "rotate", "scale", "pivot"))
        A = euler_matrix(r) * s
        out = rigid(piv + t - A @ piv, A) @ out
    return out


# -- where things are ------------------------------------------------------------------------------------------------------
class Places:
    """Where the objects of a scene are at one frame. ``motion``: where simulated things were (camera/motion.py)."""

    def __init__(self, data: dict, scene, frame: float, motion=None):
        self.data, self.scene, self.frame, self.motion = data, scene, float(frame), motion
        self.fps = float(scene.settings.fps) if scene is not None else 24.0
        self._hung: dict[str, np.ndarray] = {}
        self._done: dict[str, np.ndarray] = {}
        self._busy: set[str] = set()
        self._own: dict[str, np.ndarray | None] = {}
        self.paths: dict[str, Any] = {}  # the curves at this frame (constraints.py)
        self._times: dict[float, Places] = {self.frame: self}  # shared by the places at other frames that this one asks for, as are:
        self.trails: Any = {}
        self.signs: dict[str, str | None] = {}

    def at(self, frame: float) -> Places:
        """The same objects at another frame."""
        got = self._times.get(frame)
        if got is None:
            got = Places(self.data, self.scene, frame, self.motion)
            got._times, got.trails, got.signs = self._times, self.trails, self.signs
            self._times[frame] = got
        return got

    def number(self, name: str, c: dict, setting: str) -> float:
        """A constraint's number at this frame: its keys', else what it is set to."""
        p = CN.channel(name, c["id"], setting)
        anim = getattr(self.scene, "anim", None) or {}
        if p in (anim.get("channels") or {}) or any(p in (ly.get("channels") or {}) for ly in anim.get("layers") or ()):
            from ..anim import store as AS

            v = AS.evaluate(anim, self.frame, paths=[p]).get(p)
            if v is not None:
                return float(v)
        return float(CN.of(c, setting))

    def kind(self, name: str, part: str) -> str:
        """How ``part`` of an object is meant: a joint of a character, or points of a mesh."""
        if not part:
            return "OBJECT"
        return "BONE" if any(c.name == name for c in getattr(self.scene, "characters", ()) or ()) else "VERTEX"

    def hung(self, name: str) -> np.ndarray:
        """What an object hangs on puts this in front of its own place, before its constraints."""
        got = self._hung.get(name)
        if got is not None:
            return got
        now = _at(stages((self.data.get("props") or {}).get(name)), self.frame)
        if now is None or name in self._busy:  # (a loop in a file made by hand ends here)
            return EYE
        self._busy.add(name)
        try:
            out = now.matrix
            if now.parent:
                on = self.place(now.parent, now.type, now.part)
                out = _taking(on, now.takes) @ now.matrix if on is not None else EYE
        finally:
            self._busy.discard(name)
        self._hung[name] = out
        return out

    def carried(self, name: str) -> np.ndarray:
        """``F``: what is put in front of an object's own place at this frame: what it hangs on, then its constraints."""
        got = self._done.get(name)
        if got is not None:
            return got
        out = self.hung(name)
        mark = name + "/constraints"
        if CN.working(self.data, name):
            if mark in self._busy:
                return out
            self._busy.add(mark)
            try:
                out = CN.apply(self, name, out)
            finally:
                self._busy.discard(mark)
        self._done[name] = out
        return out

    def own(self, name: str) -> np.ndarray | None:
        """An object's own place, before anything carries it."""
        if name not in self._own:
            self._own[name] = self._find_own(name)
        return self._own[name]

    def _find_own(self, name: str) -> np.ndarray | None:
        node = SO.end_of(self.data, name)
        if node is None and name in self.data["nodes"] and self._is_shape(name):
            if is_camera(self.data, name):
                return self._camera(name, own=True)
            node = name
        if node is not None:
            return own_place(self.data, node, self.frame, self.fps)
        if name.startswith(LIGHT):
            li = _light(self.scene, name)
            return None if li is None else rigid(li["position"], _facing(li["direction"]))
        return self._simulated(name, "")

    def place(self, name: str, type: str = "OBJECT", part: str = "") -> np.ndarray | None:
        """The world frame of an object, of a character's joint, or on points of a mesh; None when there is no such thing."""
        node = SO.end_of(self.data, name)
        if node is None and name in self.data["nodes"] and self._is_shape(name):
            node = name
            if is_camera(self.data, name):
                return self._camera(name)
        if node is not None:
            if type == "VERTEX":
                return self._on_points(node, part)
            return self.carried(name) @ own_place(self.data, node, self.frame, self.fps)
        own = self._simulated(name, part) if type == "BONE" and part else self.own(name)
        return None if own is None else self.carried(name) @ own

    def _camera(self, name: str, own: bool = False) -> np.ndarray | None:
        from .render_camera import camera_at

        asked = _solving.get()
        if self.scene is None or name in asked:  # (it follows something that hangs on it)
            return None
        was = _solving.set(asked | {name})
        try:
            if own:
                from ..camera import solve as S

                cam = S.path(self.scene, name, self.frame, self.motion).at(self.frame)
            else:
                cam = camera_at(self.scene, self.frame, name, self.motion)
        finally:
            _solving.reset(was)
        return None if cam is None else camera_frame(cam)

    def _is_shape(self, name: str) -> bool:
        return self.scene is None or name not in self.scene.object_names()

    def _simulated(self, name: str, joint: str) -> np.ndarray | None:
        from ..camera import motion as M

        scene = self.scene
        for c in getattr(scene, "characters", ()) or ():
            if c.name == name:
                return _character(c, joint, self.frame / self.fps)
        for b in getattr(scene, "animated_boxes", ()) or ():
            if b.name == name and b.keys:
                from ..solvers.animated import sample

                p, q = sample(b, self.frame / self.fps)
                return rigid(p, quat_matrix(q))
        where = self.motion.at(name, self.frame) if self.motion is not None else None
        turn = self.motion.turn_at(name, self.frame) if self.motion is not None else None
        for b in getattr(scene, "rigid_boxes", ()) or ():
            if b.name == name:
                start = b.start_pose()
                return rigid(start[:3] if where is None else where, quat_matrix(start[3:] if turn is None else turn))
        for f in getattr(scene, "forces", ()) or ():
            if f.name == name:
                from ..coupling.forces import at_frame, pose

                return rigid(*pose(at_frame(f, self.frame)))
        if where is None:
            where = M.start(scene, name) if scene is not None else None
        return None if where is None else rigid(where)

    def _on_points(self, node: str, part: str) -> np.ndarray | None:
        """On one point of a mesh (its place), or on three (their middle, with the turn of their triangle)."""
        from . import nodegraph as G

        want = point_numbers(part)
        key = SO.of_node(self.data, node)
        out = G.Graph(self.data).evaluate(node, {}, self.frame, self.fps)
        P = next((v.P for v in out.values() if hasattr(v, "P")), None)
        if P is None or not want or max(want) >= len(P):
            return None
        p = np.asarray(P, float)[want]
        on = self.carried(key or node)
        p = p @ on[:3, :3].T + on[:3, 3]
        if len(p) == 1:
            return rigid(p[0])
        x = p[1] - p[0]
        z = np.cross(x, p[2] - p[0])
        if np.linalg.norm(z) < 1e-12:
            return rigid(p.mean(0))
        x, z = x / np.linalg.norm(x), z / np.linalg.norm(z)
        return rigid(p.mean(0), np.stack([x, np.cross(z, x), z], 1))


def camera_frame(cam: dict) -> np.ndarray:
    """Where a camera is and how it is held, from its picture settings."""
    return rigid(cam["eye"], _facing(np.subtract(cam["target"], cam["eye"]), cam.get("up") or (0.0, 0.0, 1.0)))


def is_camera(data: dict, name: str) -> bool:
    from . import nodegraph as G

    n = data["nodes"].get(name)
    return n is not None and G.type_for(n).category == "camera"


def point_numbers(part: str) -> list[int]:
    """The points of "12" or "12, 40, 77"; [] when it is neither one nor three numbers."""
    try:
        out = [int(x) for x in part.split(",")]
    except ValueError:
        return []
    return out if len(out) in (1, 3) and min(out) >= 0 and len(set(out)) == len(out) else []


def _character(c, joint: str, t: float) -> np.ndarray:
    """A character's own frame (on the ground, under it) or that of one of its joints, as it is posed at ``t`` seconds."""
    from ..solvers.character import root_at, root_matrix

    at = np.asarray(c.position, float)
    if joint:
        from ..character import constraints as CO
        from ..character import motion as CM

        try:
            lim = CM._limits(c)
            i = joint_number(lim, joint)
        except (ImportError, OSError, ValueError, KeyError):
            i = None  # its package is not there: the whole body
        moved = bool(c.rig) and (c.rig.get("breath") or CO.works(c))  # by the breath or the constraints
        if i is not None and (moved or c.arm_room or c.armor and c.armor.get("arms_out", True)):
            return _worn_joint(c, str(lim.sk.joints[i]), t)
        if i is not None:
            tr = CM.sample(c, [t * float(c.fps)], lim)
            return rigid(np.asarray(tr.joints[0, i], float) + at, np.asarray(tr.turns[0, i], float))
    M = np.asarray(root_matrix(root_at(c, t)), float).copy()
    M[:3, 3] += at
    return M


def _worn_joint(c, joint: str, t: float) -> np.ndarray:
    """A joint as it is drawn: with the breath, the constraints, and arms that armor or thick clothes hold out."""
    from ..character.core.skinning import world_from_spec
    from ..solvers.character import load_character, root_at, root_matrix, worn_pose_at

    ch = load_character(c)
    M = np.asarray(root_matrix(root_at(c, t)), float) @ np.asarray(world_from_spec(ch, worn_pose_at(c, t)), float)[[str(n) for n in ch.skeleton.joints].index(joint)]
    M[:3, 3] += np.asarray(c.position, float)
    return M


def joint_number(lim, joint: str) -> int | None:
    names = [str(j) for j in lim.sk.joints]
    if joint in names:
        return names.index(joint)
    low = [j.lower() for j in names]
    return low.index(joint.lower()) if joint.lower() in low else None


# -- pictures ----------------------------------------------------------------------------------------------------------
def placed(data: dict, scene, frame: float, motion=None, still: Iterable[str] = ()) -> dict:
    """The graph to cook for a picture at ``frame``: every attached shape carried to where it is. The same object when nothing
    is attached. ``still``: objects left at their own place (one that is being modelled)."""
    on = [k for k in carried_names(data) if k not in still]
    if not on:
        return data
    where = Places(data, scene, frame, motion)
    out = data
    for k in on:
        node = SO.end_of(data, k)
        if node is None:
            continue
        F = where.carried(k)
        if not np.allclose(F, EYE, atol=1e-12):
            out = _carry(out, node, F, fork=out is data)
    return out


def _carry(data: dict, node: str, F: np.ndarray, fork: bool) -> dict:
    """``data`` with what ``node`` makes carried by ``F``. The node keeps its name, so whoever asks for it gets the carried one."""
    from . import nodegraph as G

    kind = next((s for s in G.type_for(data["nodes"][node]).outputs if s.type in MOVER), None)
    if kind is None:
        return data
    if fork:
        data = {**data, "nodes": dict(data["nodes"]), "links": list(data["links"])}
    type_, wire = MOVER[kind.type]
    own = node + OWN
    n = data["nodes"][own] = data["nodes"][node]
    links = []
    for e in data["links"]:
        if e["to"] == node:
            e = {**e, "to": own}
        if e["from"] == node:
            e = {**e, "out": wire} if e["out"] == kind.name else {**e, "from": own}
        links.append(e)
    steps = _steps(F, kind.type)
    t = G.NODE_TYPES[type_]
    before, out = own, kind.name
    for i, p in enumerate(steps):
        k = node if i == len(steps) - 1 else f"{own}{i}"
        data["nodes"][k] = {"type": type_, "version": t.version, "params": {**{a: G._plain(v) for a, v in t.defaults.items()}, **p},
                            "pos": n["pos"], **({"net": n["net"]} if n.get("net") else {})}  # fmt: skip
        links.append({"from": before, "out": out, "to": k, "in": wire})
        before, out = k, wire
    data["links"] = links
    return data


def _steps(F: np.ndarray, kind: str) -> list[dict]:
    """``F`` as settings of transform steps. A field scales evenly. An uneven scale that is not along the shape's own axes takes
    three: turn, scale, turn."""
    from .field_nodes import _euler

    x, R, k = split(F)
    nums = lambda v: [float(a) for a in v]  # noqa: E731
    if kind == "field":
        return [{"translate": nums(x), "rotate": _euler(R), "scale": float(k)}]
    if np.allclose(F[:3, :3], k * R, atol=1e-9 * max(k, 1.0)):
        return [{"translate": nums(x), "rotate": _euler(R), "scale": [k] * 3}]
    U, s, Vt = np.linalg.svd(F[:3, :3])
    if np.linalg.det(U) < 0.0:
        U, s = U * [1.0, 1.0, -1.0], s * [1.0, 1.0, -1.0]
    if np.linalg.det(Vt) < 0.0:
        Vt, s = (Vt.T * [1.0, 1.0, -1.0]).T, s * [1.0, 1.0, -1.0]
    return [{"rotate": _euler(Vt)}, {"scale": nums(s)}, {"translate": nums(x), "rotate": _euler(U)}]


def moves(g, node: str) -> bool:
    """Whether what ``node`` ends is carried to other places from frame to frame (``g``: a Graph)."""
    data = g.data
    if not data.get("props"):
        return False
    key = next((k for k in carried_names(data) if SO.end_of(data, k) == node), None)
    return key is not None and _moves(g, key, set())


def _moves(g, name: str, seen: set[str]) -> bool:
    if name in seen:
        return False
    seen.add(name)
    st = stages((g.data.get("props") or {}).get(name))
    if len(st) > 1 or CN.working(g.data, name):  # (a constraint's keys, its travel or its trail)
        return True
    for p in [s.parent for s in st if s.parent]:
        node = SO.end_of(g.data, p)
        if node is None:
            return True  # a character, a box: it may move at any frame
        steps = SO.upstream(g.data, node) | {node} if st[0].type == "VERTEX" else set(placing(g.data, node))
        if any(g.time_dependent(k) for k in steps) or _moves(g, p, seen):
            return True
    return False


# -- cameras and lamps ---------------------------------------------------------------------------------------------------
def carry_camera(cam: dict | None, scene, name: str, frame: float, motion=None) -> dict | None:
    """A camera's picture settings, carried by what the camera hangs on."""
    data = getattr(scene, "graph", None) or {}
    if not cam or not name or not (CN.working(data, name) or stages((data.get("props") or {}).get(name))):
        return cam
    x, R, _ = split(Places(data, scene, frame, motion).carried(name))
    out = dict(cam)
    out["eye"] = [float(v) for v in R @ np.asarray(cam["eye"], float) + x]
    out["target"] = [float(v) for v in R @ np.asarray(cam["target"], float) + x]
    out["up"] = [float(v) for v in R @ np.asarray(cam.get("up") or (0.0, 0.0, 1.0), float)]
    return out


def lamps(scene) -> list[str]:
    """The lamps that hang on something or have constraints."""
    return [k for k in carried_names(getattr(scene, "graph", None)) if k.startswith(LIGHT)]


def carry_look(look, scene, frame: float, motion=None, view: bool = False):
    """A Look with its attached lamps where they are at ``frame``, without those that their groups hide in renders (or in the
    ``view``); the same one when there are none."""
    from . import groups

    off = groups.off(getattr(scene, "graph", None), "view" if view else "render")
    if any(LIGHT + li.name in off for li in look.lights):
        look = replace(look, lights=[li for li in look.lights if LIGHT + li.name not in off])
    on = {k[len(LIGHT):]: k for k in lamps(scene)}
    if not on or not any(li.name in on for li in look.lights):
        return look
    where = Places(scene.graph, scene, frame, motion)
    out = []
    for li in look.lights:
        if li.name in on:
            x, R, _ = split(where.carried(on[li.name]))
            li = replace(li, position=tuple(float(v) for v in R @ np.asarray(li.position, float) + x),
                         direction=tuple(float(v) for v in R @ np.asarray(li.direction, float)))
        out.append(li)
    return replace(look, lights=out)


def carry_by(look, name: str, x: np.ndarray, R: np.ndarray):
    """A Look with one lamp (``light:key``) turned by ``R`` and then moved by ``x``."""
    turn = lambda v: tuple(float(a) for a in R @ np.asarray(v, float))  # noqa: E731
    return replace(look, lights=[replace(li, position=tuple(float(a) for a in x + turn(li.position)), direction=turn(li.direction))
                                 if LIGHT + li.name == name else li for li in look.lights])  # fmt: skip


def check(data: dict) -> None:
    """Refuse a file whose objects hang on something in a way that can't be."""
    from ..scene.object_props import COMMON_BY_KEY, PropError
    from .nodegraph import GraphError

    for k, p in (data.get("props") or {}).items():
        if not isinstance(p, dict):
            raise GraphError(f"the settings of {k!r} are not settings")
        for key in {*KEYS, CN.KEY, "sets"} & set(p):
            try:
                COMMON_BY_KEY[key].check(p[key])
            except PropError as e:
                raise GraphError(f"{k!r}: {e}") from None
        if any(loops(data, k, up) for up in parents_of(data, k)):
            raise GraphError(f"{k!r} hangs on itself")
        if any(loops(data, k, up) for up in CN.targets(data, k)):
            raise GraphError(f"a constraint of {k!r} leads back to itself")


def _light(scene, name: str) -> dict | None:
    rows = (getattr(scene, "lighting", None) or {}).get("lights") or ()
    return next((r for r in rows if r.get("name") == name[len(LIGHT):]), None)


def _facing(d, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Axes with -Z along ``d`` and Y as near to ``up`` as it can be."""
    z = -np.asarray(d, float)
    n = np.linalg.norm(z)
    z = z / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])
    x = np.cross(np.asarray(up, float), z)
    if np.linalg.norm(x) < 1e-6:  # straight up or down
        x = np.cross([0.0, 1.0, 0.0] if abs(z[1]) < 0.99 else [1.0, 0.0, 0.0], z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


# -- simulations ---------------------------------------------------------------------------------------------------------
MOST_FRAMES = 20_000  # of a path written down for a simulation
PATHS = ("animated_boxes", "forces", "gas_sources")  # what can hang on something and is part of a simulation


def simulated_child(scene, name: str) -> str:
    """Which list of the scene holds ``name``, when it is one that a simulation can carry along a path; else ""."""
    return next((k for k in PATHS if any(o.name == name for o in getattr(scene, k, ()) or ())), "")


def known_before(scene, data: dict, name: str, seen: frozenset = frozenset()) -> bool:
    """Whether where ``name`` is follows from keys alone, so a simulation can be told before it runs."""
    if name in seen:
        return True
    if SO.end_of(data, name) is None and not any(o.name == name for k in ("characters", "animated_boxes", "forces", "gas_sources")
                                                 for o in getattr(scene, k, ()) or ()):  # fmt: skip
        if name not in data["nodes"] or CN._own_curve(data, name, 0.0, float(scene.settings.fps)) is None:  # a curve just drawn
            return False
    return all(known_before(scene, data, p, seen | {name}) for p in needs(data, name))


def needs_motion(scene) -> bool:
    """Whether something hangs on, or looks at, what the simulation moves."""
    data = getattr(scene, "graph", None) or {}
    return any(not known_before(scene, data, k) for k in carried_names(data))


def for_sim(scene):
    """The scene a simulation is built from: what hangs on something gets its path as keys. The same object when nothing that
    the simulation holds is attached."""
    data = getattr(scene, "graph", None) or {}
    on = carried_names(data)
    if not on:
        return scene
    sims = [k for k in on if simulated_child(scene, k)]
    cols = [c for c in getattr(scene, "field_colliders", ()) if c.name.endswith(SO.COLLIDER) and c.name[: -len(SO.COLLIDER)] in on]
    if not sims and not cols:
        return scene
    new = replace(scene)
    for k in sims:
        kind = simulated_child(scene, k)
        rows = list(getattr(new, kind))
        i = next(i for i, o in enumerate(rows) if o.name == k)
        rows[i] = _on_path(scene, data, k, rows[i], kind)
        setattr(new, kind, rows)
    if cols:
        graph, rows = data, list(new.field_colliders)
        for c in cols:
            path = _path(scene, data, c.name[: -len(SO.COLLIDER)])
            i = rows.index(c)
            keys = _keyframes(path, scene.settings.fps, lambda x, R: (x, R))
            if all(k.position == keys[0].position and np.allclose(k.rotation, keys[0].rotation) for k in keys):  # it stands still
                rows[i] = replace(c, position=keys[0].position, rotation=keys[0].rotation, keys=[])
            else:
                rows[i] = replace(c, keys=keys)
            size = path[0][3]
            if abs(size - 1.0) > 1e-9:  # a collider has a place and a turn; its size goes into its field
                graph = _carry(graph, c.node, np.diag([size, size, size, 1.0]), fork=graph is data)
        new.field_colliders, new.graph = rows, graph
    return new


def gas_paths(scene) -> dict[str, list]:
    """The paths that :func:`for_sim` gave to gas sources, as plain numbers."""
    return {s.name: [[float(f), *np.ravel(x).tolist(), *np.ravel(R).tolist()] for f, x, R in s.path]
            for s in getattr(scene, "gas_sources", ()) or () if getattr(s, "path", None)}


def _path(scene, data: dict, name: str) -> list[tuple[int, np.ndarray, np.ndarray, float]]:
    """(frame, place, turn, size) of ``F`` at every frame until nothing in it moves any more."""
    out = []
    where = Places(data, scene, 0.0)
    for f in range(last_frame(scene, data, name) + 1):
        out.append((f, *split(where.at(float(f)).carried(name))))
    return out


def last_frame(scene, data: dict, name: str) -> int:
    """The last frame at which something that carries ``name`` still moves."""
    from . import move_nodes as M
    from . import nodegraph as G

    fps = float(scene.settings.fps)
    g = G.Graph({k: v for k, v in data.items() if k != "props"})  # (what carries a node is counted by itself)
    last, more_after, todo, seen = 0.0, 0.0, [name], set()
    pointed = {s.parent for st in attached(data).values() for s in st if s.type == "VERTEX"}  # on their points: every step counts
    pointed |= {c["target"] for k in CN.held(data) for c in CN.rows(data, k) if c.get("target") and (c.get("part") or c["type"] == "follow_path")}
    anim = getattr(scene, "anim", None) or {}
    chans, own = CN.keyed(anim), anim.get("channels") or {}
    while todo:
        k = todo.pop()
        if k in seen:
            continue
        seen.add(k)
        st = stages((data.get("props") or {}).get(k))
        last = max([last, *(s.frame for s in st if math.isfinite(s.frame))])
        todo += needs(data, k)
        for c in CN.rows(data, k) if CN.working(data, k) else ():
            if c.get("mute"):
                continue
            more_after += CN.settles(c)
            if c["type"] == "follow_path" and not CN.of(c, "fixed_position"):
                offset = CN.channel(k, c["id"], "offset")
                ends = CN.of(c, "clamp") and sum(p == offset for p, _ in chans) == (offset in own)  # (a layer's says no end)
                last = max(last, CN.of(c, "start_frame") + _offset_at_end(c, own.get(offset)) + CN.of(c, "frames") if ends else 1000.0)
        for p, ch in chans:
            if p.startswith(f"{CN.OWNER}{k}/"):
                last = max(last, *(_ends(ch)))
        node = SO.end_of(data, k)
        if node is not None:
            for n in SO.upstream(data, node) | {node} if k in pointed else placing(data, node):
                if not g.nodes[n].get("expr") and not g.nodes[n].get("anim") and (end := M.ends_at(g.nodes[n], fps)) is not None:
                    last = max(last, end)
                elif g.time_dependent(n) and (g.nodes[n].get("expr") or not g.nodes[n].get("anim")):
                    last = max(last, 1000.0)  # an expression says no end
                last = max([last, *(float(key["f"] if isinstance(key, dict) else key[0]) for keys in g.nodes[n].get("anim", {}).values() for key in keys)])
                last = max([last, *(e for c, v in g.nodes[n].get("curves", {}).items() for e in _ends({"keys": g.nodes[n].get("anim", {}).get(c, []), **v}))])
        for c in getattr(scene, "characters", ()) or ():
            if c.name == k:
                from ..anim.layers import reach

                more = reach(getattr(c, "layers", None) or [])
                last = max([last, *(float(key.time) * fps for key in c.keys), *((more[1] * fps / float(c.fps),) if more else ())])
                if c.rig:
                    from ..solvers.character import moves_until

                    until = moves_until(c) * fps
                    last = max(last, until if math.isfinite(until) else last)
        for b in getattr(scene, "animated_boxes", ()) or ():
            if b.name == k:
                last = max([last, *(float(key.time) * fps for key in b.keys)])
        for f in getattr(scene, "forces", ()) or ():
            if f.name == k:
                last = max([last, *(float(key[0]) for keys in (f.anim or {}).values() for key in keys)])
    return min(int(math.ceil(last + (more_after if last > 0.0 else 0.0))), MOST_FRAMES)


def _offset_at_end(c: dict, ch) -> float:
    """Follow Path's Offset once its keys are over (that they move it until then is counted by themselves)."""
    from ..anim import curve as C
    from ..anim import keys as K

    keys = C.channel_parts(ch)[0] if ch is not None else []
    return float(C.value_at(ch, max(K.frame(k) for k in keys))) if keys else float(CN.of(c, "offset"))


def _ends(ch) -> tuple[float, ...]:
    """The last frame at which a keyed channel changes, with what its modifiers add; nothing says no end: 1000."""
    from ..anim import curve as C
    from ..anim import keys as K
    from ..anim import modifiers as M

    keys, more, mods = C.channel_parts(ch)
    if not keys:
        return (0.0,)
    end = float(K.frame(keys[-1]))
    for m in mods:
        if m.get("mute"):
            continue
        if m["type"] in ("noise", "cycles", "function", "generator"):
            return (1000.0,)
        end += M.memory(m) if m["type"] in ("lag", "spring") else 0.0 if m["type"] == "limits" else M.reach([m])[1]
    return (end if more == "hold" else 1000.0,)


def _keyframes(path, fps: float, own) -> list:
    from ..scene.scene import Keyframe
    from .field_nodes import _euler
    from .object_commands import _near

    out: list[Any] = []
    r = [0.0] * 3
    for f, x, R, _ in path:
        p, Q = own(x, R)
        r = _near(_euler(Q), r)
        if len(out) > 1 and out[-1].position == out[-2].position == tuple(float(v) for v in p) and np.allclose([out[-1].rotation, out[-2].rotation], [r, r]):
            out.pop()  # it stands still: two keys hold it
        out.append(Keyframe(f / fps, (float(p[0]), float(p[1]), float(p[2])), (float(r[0]), float(r[1]), float(r[2]))))
    return out


def _on_path(scene, data: dict, name: str, o, kind: str):
    """A simulated child with its path written into it."""
    from ..solvers.animated import sample

    fps = float(scene.settings.fps)
    st = stages(data["props"][name])
    if kind != "animated_boxes" and not CN.working(data, name) and len(st) == 1 and st[0].type == "OBJECT" and any(b.name == st[0].parent for b in scene.rigid_boxes):
        return _riding(scene, data, st[0], o, kind)
    path = _path(scene, data, name)
    size = path[0][3]
    if kind == "animated_boxes":
        end = max([path[-1][0], *(int(math.ceil(k.time * fps)) for k in o.keys)])
        path += [(f, *path[-1][1:]) for f in range(path[-1][0] + 1, end + 1)]
        own = {f: sample(o, f / fps) for f, *_ in path}
        at = iter(path)

        def world(x, R):
            f, _, _, k = next(at)
            p, q = own[f]
            return x + k * R @ p, R @ quat_matrix(q)

        return replace(o, keys=_keyframes(path, fps, world), half_extents=tuple(float(h * size) for h in o.half_extents))
    if kind == "forces":
        from ..coupling.forces import at_frame, pose

        rows = []
        for f, x, R, k in path:
            p, Q = pose({**at_frame(o, f), "attach_to": ""})
            rows.append((f, x + k * R @ p, R @ Q))
        return replace(o, attach_to="", anim=_force_keys(o, rows))
    new = replace(o, attach_to="", center=tuple(float(v) for v in path[0][1] + size * path[0][2] @ np.asarray(o.center, float)),
                  size=tuple(float(v * size) for v in o.size))
    c = np.asarray(o.center, float)
    new.path = [(f, x + k * R @ c, R) for f, x, R, k in path]  # read by solvers/gas.py _ride; never saved
    return new


def _force_keys(o, rows) -> dict:
    from .field_nodes import _euler
    from .object_commands import _near

    anim = {c: v for c, v in (o.anim or {}).items() if c.split(".")[0] not in ("position", "rotation")}
    r = [0.0] * 3
    for f, p, R in rows:
        r = _near(_euler(R), r)
        for i, a in enumerate(AXES):
            anim.setdefault(f"position.{a}", []).append([float(f), float(p[i]), "linear"])
            anim.setdefault(f"rotation.{a}", []).append([float(f), float(r[i]), "linear"])
    return anim


def _riding(scene, data: dict, st: Stage, o, kind: str):
    """A force or gas source on a rigid box: the solver itself carries it, in the box's own frame."""
    from .field_nodes import _euler

    x, R, _ = split(st.matrix)
    if kind == "forces":
        from ..coupling.forces import _rotate

        return replace(o, attach_to=st.parent, position=tuple(float(v) for v in x + R @ np.asarray(o.position, float)),
                       rotation=tuple(_euler(R @ _rotate(o.rotation))))
    from ..coupling.forces import _rotate

    return replace(o, attach_to=st.parent, center=tuple(float(v) for v in x + R @ np.asarray(o.center, float)),
                   rotation=tuple(_euler(R @ _rotate(o.rotation))))


__all__ = ["KEYS", "LIGHT", "MOVER", "Places", "Stage", "attached", "base_of", "carried_names", "carry_by", "carry_camera", "carry_look", "chain", "check", "children", "for_sim", "camera_frame", "gas_paths", "is_camera", "joint_number", "known_before",
           "lamps", "loops", "moves", "needs", "needs_motion", "own_place", "parent_at", "parents_of", "placed", "point_numbers", "rigid", "simulated_child", "split", "stages"]
