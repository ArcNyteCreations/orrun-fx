# SPDX-License-Identifier: GPL-3.0-or-later
"""Drivers: one thing on a character moves another (docs/POSING.md, "Drivers"), as in Blender.

``Character.rig["drivers"]`` is a list, worked in its order: {``id``, ``to``: what it moves, ``reads``: [what it reads, ...], ``how`` they
become one number (sum, average, min, max or an ``expression``), ``map``: [[read, given], ...] that number to the one it gives, ``mix``
with what is keyed there (replace, add or multiply), ``mute``}.

What it moves is a channel of the character ("face:jawOpen", "shape:<name>", "breath:effort", "ik:l_arm", "stretch:l_arm",
"constraint:<id>.influence", "muscle:<name>", "curve:<id>.<point>.<axis>", "bendy:<joint>.<setting>"), "turn:<joint>.<degree of freedom>", or a setting of a thing in the scene,
"object:<name>.<setting>", which is kept as keys on it and brought up to date with every edit (``bake``).
What it reads: ``turn`` of a joint, ``place`` of a joint or an object along an axis, ``distance`` or ``angle`` between two, ``channel`` of the
character, ``frame``. It reads the pose as it would be without any driver, so nothing can go round in a circle; a channel that an earlier
driver moves is read as that one left it."""

from __future__ import annotations

import ast
import dataclasses
import re
from collections import OrderedDict
from typing import Any

import numpy as np

KEY = "drivers"
TURN = "turn:"
OBJECT = "object:"
CHANNELS = ("face:", "shape:", "breath:", "ik:", "stretch:", "constraint:", "muscle:", "curve:", "bendy:")
HOWS = ("sum", "average", "min", "max", "expression")
MIXES = ("replace", "add", "multiply")
READS = {"turn": ("joint", "dof"), "place": ("of", "axis", "space"), "distance": ("of", "to"), "angle": ("of", "to"), "channel": ("channel",),
         "frame": ()}  # fmt: skip
SPACES = ("world", "body")
MOST = 128
_POSES: OrderedDict = OrderedDict()  # (what a character says, frame) -> what its drivers give
_SAID: OrderedDict = OrderedDict()  # character -> (what it was made of, a short name for that, the character without its drivers)


def rows(rig: dict | None) -> list[dict]:
    return (rig or {}).get(KEY) or []


def working(c) -> list[dict]:
    return [d for d in rows(getattr(c, "rig", None)) if not d.get("mute")]


def fresh_id(rig: dict) -> str:
    have = {d["id"] for d in rows(rig)}
    return next(f"driver{i}" for i in range(1, MOST + 2) if f"driver{i}" not in have)


# -- what is kept ------------------------------------------------------------------------------------------------------
def checked(v: Any) -> list[dict]:
    if not isinstance(v, list | tuple) or len(v) > MOST:
        raise ValueError(f"rig drivers: a list of at most {MOST}")
    out, seen = [], set()
    for d in v:
        one = checked_one(d)
        if not one["id"] or one["id"] in seen:
            raise ValueError(f"rig drivers: each has an id of its own, got {one['id']!r}")
        seen.add(one["id"])
        out.append(one)
    return out


def checked_one(d: Any) -> dict:
    if not isinstance(d, dict) or set(d) - {"id", "to", "reads", "how", "expression", "map", "mix", "mute"}:
        raise ValueError(f"a driver has id, to, reads, how, expression, map, mix and mute; got {d!r}"[:300])
    what = f"driver {d.get('id', '')}".strip()
    to = str(d.get("to", ""))
    if not (to.startswith(CHANNELS) and to.partition(":")[2]) and not re.fullmatch(r"(turn|object):[^.]+\..+", to):
        raise ValueError(f"{what}: it moves {', '.join(p + '...' for p in (*CHANNELS, TURN, OBJECT))}; got {to!r}")
    how, mix = d.get("how", "sum"), d.get("mix", "replace")
    if how not in HOWS:
        raise ValueError(f"{what}: how is one of {', '.join(HOWS)}, got {how!r}")
    if mix not in MIXES:
        raise ValueError(f"{what}: mix is one of {', '.join(MIXES)}, got {mix!r}")
    if to.startswith(OBJECT) and mix != "replace":
        raise ValueError(f"{what}: a setting of an object is replaced, not added to")
    reads = [_read(what, r, i) for i, r in enumerate(d.get("reads") or ())]
    if not reads and how != "expression" or len(reads) > 16:
        raise ValueError(f"{what}: it reads 1 to 16 things")
    if len({r["name"] for r in reads}) != len(reads):
        raise ValueError(f"{what}: two of the things it reads have one name")
    out = {"id": str(d.get("id", "")), "to": to, "reads": reads, "how": how, "mix": mix}
    if how == "expression":
        out["expression"] = str(d.get("expression", ""))
        _parsed(out["expression"], tuple(r["name"] for r in reads))
    pts = [[float(x) for x in p] for p in d.get("map") or ()]
    if pts:
        if len(pts) > 64 or any(len(p) != 2 or not np.isfinite(p).all() for p in pts):
            raise ValueError(f"{what}: map is a list of [read, given]")
        pts.sort(key=lambda p: p[0])
        if any(b[0] - a[0] < 1e-9 for a, b in zip(pts[:-1], pts[1:], strict=True)):
            raise ValueError(f"{what}: two points of the map stand at one place")
        out["map"] = pts
    if d.get("mute"):
        out["mute"] = True
    return out


def _read(what: str, r: Any, i: int) -> dict:
    if not isinstance(r, dict) or r.get("kind") not in READS:
        raise ValueError(f"{what}: it reads a {', '.join(READS)}; got {r!r}"[:300])
    kind = r["kind"]
    if set(r) - {"name", "kind", *READS[kind]}:
        raise ValueError(f"{what}: {kind} has {', '.join(READS[kind]) or 'no settings'}; got {sorted(r)}")
    name = str(r.get("name") or "abcdefghijklmnop"[i % 16])
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,31}", name):
        raise ValueError(f"{what}: {name!r} is no name for something it reads")
    out = {"name": name, "kind": kind}
    for k in READS[kind]:
        v = str(r.get(k, {"axis": "z", "space": "world"}.get(k, "")))
        if not v:
            raise ValueError(f"{what}: {kind} needs {k}")
        out[k] = v
    if out.get("axis", "z") not in ("x", "y", "z"):
        raise ValueError(f"{what}: axis is x, y or z, got {out['axis']!r}")
    if out.get("space", "world") not in SPACES:
        raise ValueError(f"{what}: space is one of {', '.join(SPACES)}, got {out['space']!r}")
    return out


class _Names(ast.NodeTransformer):
    def __init__(self, names):
        self.names = names

    def visit_Name(self, node):  # noqa: N802
        return ast.Call(ast.Name("ch", ast.Load()), [ast.Constant(node.id)], []) if node.id in self.names else node


_EXPRESSIONS: dict = {}


def _parsed(text: str, names: tuple[str, ...]):
    """The scene's own small expression language (core/animation.py), with what is read under its names."""
    from ..core.animation import AnimationError, parse

    e = _EXPRESSIONS.get((text, names))
    if e is None:
        try:
            tree = _Names({*names} - {"ch"}).visit(ast.parse(text.strip(), mode="eval").body)
        except (SyntaxError, ValueError, RecursionError) as x:
            raise ValueError(f"expression {text!r} does not parse: {x}") from None
        try:
            e = parse(ast.unparse(tree))
        except AnimationError as x:
            raise ValueError(str(x)) from None
        if set(e.refs) - set(names):
            raise ValueError(f"expression {text!r}: it reads {', '.join(names)}, not {sorted(set(e.refs) - set(names))[0]!r}")
        if len(_EXPRESSIONS) > 512:
            _EXPRESSIONS.clear()
        _EXPRESSIONS[text, names] = e
    return e


def objects(rig: dict, own: str = "") -> set[str]:
    """What the drivers need the places of: "object" or "character|joint" (character/follow.py)."""
    out = set()
    for d in rows(rig):
        for r in d["reads"]:
            out |= {r[k][len(OBJECT) :] for k in ("of", "to") if str(r.get(k, "")).startswith(OBJECT)}
    return {w for w in out if w.partition("|")[0] != own}


# -- working them out --------------------------------------------------------------------------------------------------
class _Seen:
    """The pose of one moment, as the drivers read it."""

    def __init__(self, c, lim, t: float, euler: dict | None = None, root=None):
        from ..solvers.character import pose_at, pose_dofs, root_at

        self.c, self.lim, self.t, self.f = c, lim, t, t * float(c.fps)
        self.q = np.asarray(pose_dofs(lim, pose_at(c, t, lim) if euler is None else euler), float).reshape(-1)
        self.root = root_at(c, t) if root is None else root
        self._world = None
        self.given: dict[str, float] = {}  # what the drivers before gave

    def turn(self, joint: str, dof: str) -> float:
        k = self.lim._index.get((joint, dof))
        return 0.0 if k is None else float(self.q[k])

    def at(self, what: str, space: str = "world") -> np.ndarray | None:
        """(4, 4) of a joint of the body or, "object:...", of something else."""
        from ..solvers.character import root_matrix
        from .follow import track_at

        M = root_matrix(self.root)
        M[:3, 3] += np.asarray(self.c.position, float)
        if what.startswith(OBJECT):
            T = track_at(self.c.rig, what[len(OBJECT) :], self.f)
            return None if T is None else np.linalg.inv(M) @ T if space == "body" else T
        if what not in self.lim.sk.joints:
            return None
        if self._world is None:
            R, x = self.lim.world(self.q[None])
            self._world = R[0], x[0]
        i = self.lim.sk.index(what)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = self._world[0][i], self._world[1][i]
        return T if space == "body" else M @ T

    def read(self, r: dict) -> float:
        kind = r["kind"]
        if kind == "turn":
            return self.turn(r["joint"], r["dof"])
        if kind == "frame":
            return self.f
        if kind == "channel":
            return self.given.get(r["channel"], keyed(self.c, r["channel"], self.f))
        A = self.at(r["of"], r.get("space", "world"))
        if kind == "place":
            return 0.0 if A is None else float(A[:3, 3]["xyz".index(r["axis"])])
        B = self.at(r["to"])
        if A is None or B is None:
            return 0.0
        if kind == "distance":
            return float(np.linalg.norm(A[:3, 3] - B[:3, 3]))
        U, V = (np.linalg.qr(X[:3, :3])[0] for X in (A, B))
        U, V = (X * np.sign(np.sum(X * Y[:3, :3], 0)) for X, Y in ((U, A), (V, B)))
        return float(np.degrees(np.arccos(np.clip((np.trace(U.T @ V) - 1) / 2, -1, 1))))


def usual(c, channel: str) -> float:
    """A channel's value when nothing is keyed there."""
    kind, _, name = channel.partition(":")
    if kind == "breath":
        from .breath import DIALS

        return float((c.rig.get("breath") or {}).get(name, DIALS[name][0])) if name in DIALS else 0.0
    if kind == "stretch":
        return 1.0
    if kind == "constraint":
        from ..rig import bone_constraints as BC
        from .constraints import every

        own, _, setting = name.rpartition(".")
        x = next((x for _j, x in every(c.rig) if x["id"] == own), None)
        v = 0.0 if x is None else BC.of(x, setting)
        return float(v) if isinstance(v, int | float) else 0.0
    return 0.0


def keyed(c, channel: str, f: float) -> float:
    from ..anim.curve import value_at

    ch = c.channels.get(channel)
    return float(value_at(ch, f)) if ch else usual(c, channel)


def mapped(pts: list | None, v: float) -> float:
    """The number on the map: a soft curve through its points, held before the first and after the last; two points go straight."""
    if not pts:
        return v
    x, y = np.array(pts, float).T
    if len(x) <= 2:
        return float(np.interp(v, x, y))
    from scipy.interpolate import PchipInterpolator

    return float(PchipInterpolator(x, y)(min(max(v, x[0]), x[-1])))


def mixed(mix: str, was: float, v: float) -> float:
    return v if mix == "replace" else was + v if mix == "add" else was * v


def number(d: dict, s: _Seen) -> tuple[float, float]:
    """(what a driver reads, what it gives) at one moment."""
    vals = {r["name"]: s.read(r) for r in d["reads"]}
    v = list(vals.values())
    if d["how"] == "expression":
        from ..core.animation import AnimationError

        fps = float(s.c.fps)
        try:
            got = _parsed(d["expression"], tuple(vals)).evaluate({"F": s.f, "T": s.t, "FPS": fps, "value": keyed(s.c, d["to"], s.f), "I": 0}, vals.__getitem__)
        except AnimationError:  # a division by nothing at this frame: it gives nothing
            got = 0.0
    else:
        got = float({"sum": np.sum, "average": np.mean, "min": np.min, "max": np.max}[d["how"]](v))
    return got, mapped(d.get("map"), got)


def _plain(c):
    """The character without its drivers: what they read."""
    out = dataclasses.replace(c)
    object.__setattr__(out, "channels", c.channels)
    object.__setattr__(out, "rig", {k: v for k, v in c.rig.items() if k != KEY})
    return out


def without(c, to: str):
    """The character with nothing keyed or driven on channel ``to``."""
    out = dataclasses.replace(c)
    object.__setattr__(out, "channels", {k: v for k, v in c.channels.items() if k != to})
    object.__setattr__(out, "rig", {**c.rig, KEY: [d for d in rows(c.rig) if d["to"] != to]})
    return out


def _named(c) -> tuple:
    """(a short name for everything the drivers of ``c`` depend on, ``c`` without them)."""
    import hashlib

    from ..solvers.character import motion_signature

    parts = (c.channels, c.rig, c.keys, c.layers, c.live, c.contacts, c.position, c.package)
    was = _SAID.get(id(c))
    if was is not None and len(was[0]) == len(parts) and all(a is b for a, b in zip(was[0], parts, strict=True)):
        return was[1:]
    sign = hashlib.sha1(repr((motion_signature(c, float(c.fps)), tuple(c.position))).encode()).hexdigest()
    _SAID[id(c)] = (parts, sign, _plain(c))
    while len(_SAID) > 64:
        _SAID.popitem(last=False)
    return _SAID[id(c)][1:]


def given(c, t: float, euler: dict | None = None, root=None) -> dict[str, float]:
    """{what is moved: its value} of every driver at ``t`` seconds. ``euler``: the pose, when it is at hand (dragged, not keyed yet)."""
    on = working(c)
    if not on:
        return {}
    now = getattr(c, "pose_now", None)  # (time, pose, root) of a body being posed
    if euler is None and now is not None and abs(now[0] - t) < 1e-9:
        euler, root = now[1], now[2]
    from ..solvers.character import rig_limits

    lim = rig_limits(c.package, c.limits)
    if lim is None:  # its body is not on this computer
        return {}
    key, plain = None, None
    if euler is None:
        sign, plain = _named(c)
        key = (sign, round(t, 6))
        if (got := _POSES.get(key)) is not None:
            return got
    s = _Seen(_plain(c) if plain is None else plain, lim, t, euler, root)
    for d in on:
        to = d["to"]
        was = s.given[to] if to in s.given else s.turn(*to[len(TURN) :].rsplit(".", 1)) if to.startswith(TURN) else keyed(s.c, to, s.f)
        s.given[to] = mixed(d["mix"], was, number(d, s)[1])
    if key is not None:
        _POSES[key] = s.given
        while len(_POSES) > 4096:
            try:
                _POSES.popitem(last=False)
            except KeyError:
                break
    return s.given


def value(c, channel: str, f: float) -> float | None:
    """What the drivers make of ``channel`` at character frame ``f``; None when none moves it."""
    if not any(d["to"] == channel for d in working(c)):
        return None
    return given(c, f / float(c.fps)).get(channel)


def signed(c) -> str:
    """A name for everything the drivers of ``c`` depend on."""
    return _named(c)[0]


def moves(c, prefix: str) -> list[str]:
    """The channels that start with ``prefix`` and are moved by a driver."""
    return [d["to"] for d in working(c) if d["to"].startswith(prefix)]


def turned(c, euler: dict, t: float, root=None) -> dict:
    """The pose ``euler`` with the joints turned that drivers turn."""
    if not moves(c, TURN):
        return euler
    from ..solvers.character import pose_dofs, rig_limits
    from .core.rig import control

    lim = rig_limits(c.package, c.limits)
    if lim is None:
        return euler
    q = np.array(pose_dofs(lim, euler), float).reshape(-1)
    was = q.copy()
    for to, v in given(c, t, euler, root).items():
        k = lim._index.get(tuple(to[len(TURN) :].rsplit(".", 1))) if to.startswith(TURN) else None
        if k is not None:
            q[k] = v
    if np.array_equal(q, was):
        return euler
    if c.limits == "stop":
        return {**euler, **control.euler_of(lim, np.asarray(lim.project(q), float).reshape(-1))}
    new = control.euler_of(lim, q)
    touched = {to[len(TURN) :].rsplit(".", 1)[0] for to in moves(c, TURN)}
    return {**euler, **{j: v for j, v in new.items() if j in touched}}


NO_END = 1000.0  # frames that something without an end is followed for


def moved_until(c) -> float:
    """Seconds up to which what the drivers read, besides the character's own keys, still moves."""
    last = 0.0
    for d in working(c):
        for r in d["reads"]:
            if r["kind"] == "frame":
                last = max(last, NO_END)
            for k in ("of", "to"):
                if str(r.get(k, "")).startswith(OBJECT):
                    last = max(last, len((c.rig.get("tracks") or {}).get(r[k][len(OBJECT) :], ())) - 1.0)
            if (ch := c.channels.get(r.get("channel", ""))) is not None:
                from ..anim.curve import channel_parts
                from ..anim.keys import frame

                last = max([last, *(frame(k) for k in channel_parts(ch)[0])])
        if d["how"] == "expression" and {"F", "T"} & {n.id for n in ast.walk(ast.parse(d["expression"].strip(), mode="eval")) if isinstance(n, ast.Name)}:
            last = max(last, NO_END)
    return last / float(c.fps)


# -- settings of things in the scene -----------------------------------------------------------------------------------
def bake(engine) -> bool:
    """The settings of objects that drivers move, as keys on them; answers whether any changed."""
    from ..core import nodegraph as G
    from ..solvers.character import rig_limits

    scene = engine.scene
    on = [(c, d) for c in getattr(scene, "characters", ()) or () for d in working(c) if d["to"].startswith(OBJECT)]
    if not on or scene.graph is None:
        return False
    g = G.Graph.fork(scene.graph)
    changed = False
    for c, d in on:
        if rig_limits(c.package, c.limits) is None:  # its body is not on this computer: the keys stay as they were made
            continue
        try:
            node, chan = setting(d["to"][len(OBJECT) :], g)
            spec, _i = g._channel(node, chan)
        except G.GraphError:  # it is gone: the driver waits
            continue
        keys = _keys(scene, c, d["to"], spec)
        if g._node(node).get("anim", {}).get(chan) != keys:
            g._store_keys(g._mut(node), chan, keys)
            changed = True
    if changed:
        engine._publish_graph(g)
    return changed


def setting(ref: str, g) -> tuple[str, str]:
    """(node, channel) of "<object or node>.<setting>"."""
    from ..core import nodegraph as G
    from ..core import scene_objects as SO

    for i in [k for k, x in enumerate(ref) if x == "."]:
        if ref[:i] not in g.nodes and (node := SO.end_of(g.data, ref[:i])) is not None:
            return node, ref[i + 1 :]
    return G._split_ref(ref, g)


def _keys(scene, c, to: str, spec) -> list:
    from ..anim import keys as K
    from ..core import attach as AT

    fps = float(scene.settings.fps)
    n = min(int(np.ceil(max(AT.last_frame(scene, scene.graph, c.name), moved_until(c) * fps))), 5000)
    lo, hi, whole = float(spec.min), float(spec.max), bool(spec.integer or spec.toggle)
    v = [min(max(round(float(given(c, f / fps).get(to, 0.0)), 0 if whole else 6), lo), hi) for f in range(n + 1)]
    keep = [f for f in range(n + 1) if f in (0, n) or (v[f] != v[f - 1] if whole else abs(v[f] - (v[f - 1] + v[f + 1]) / 2) > 1e-6)]
    if len(set(v)) == 1:
        keep = [0]
    return [K.make(float(f), float(v[f]), "constant" if whole else "linear") for f in keep]
