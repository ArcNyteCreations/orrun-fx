# SPDX-License-Identifier: GPL-3.0-or-later
"""What a character's rig looks at in its scene: the objects that a hand or foot which leads its limb goes along with (docs/POSING.md "Hand
or joints"), and the objects, curves, surfaces and joints of others that its bone constraints point at.

A pose is worked out from the character alone, on several threads and from copies, so where a followed object is at each frame is kept
with the character (``Character.rig["tracks"]``, "object" or "character|joint"), and curves and surfaces as they are at the start
(``rig["shapes"]`` names them, constraints.SHAPES holds them). ``refresh`` brings that up to date after every edit of the scene."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict

import numpy as np

from .rig_settings import OBJECT, limbs

MOST = 5000  # frames
_JOINTS: OrderedDict = OrderedDict()


CURVES = ("clamp_to", "follow_path", "spline_ik")  # constraints whose target is a curve; a shrinkwrap's is a surface


def followed(rig: dict, own: str = "") -> list[str]:
    """What the rig of character ``own`` needs the places of: "object" or "character|joint"."""
    from ..rig.bone_constraints import looks_at
    from .constraints import every
    from .drivers import objects

    out = {w[len(OBJECT) :] for one in (rig.get("limbs") or {}).values() for _f, w in one.get("follow", ()) if w.startswith(OBJECT)}
    for _j, c in every(rig):
        out |= {f"{n}|{b}" if b else n for n, b in looks_at(c) if n and n != own}
    return sorted(out | objects(rig, own))


def _track(rig: dict, name: str, f: float):
    track = np.asarray((rig.get("tracks") or {}).get(name, ()), float)
    if not len(track):
        return None
    x = min(max(f, 0.0), len(track) - 1.0)
    i = min(int(x), max(len(track) - 2, 0))
    a, b, w = track[i], track[min(i + 1, len(track) - 1)], x - i
    return (1 - w) * a[:3] + w * b[:3], (1 - w) * a[3:7] + w * (b[3:7] if a[3:7] @ b[3:7] >= 0 else -b[3:7]), (1 - w) * a[7:] + w * b[7:]


def track_at(rig: dict, name: str, f: float, sized: bool = True) -> np.ndarray | None:
    """(4, 4) where something the rig looks at is at character frame ``f``; None when it isn't there."""
    from scipy.spatial.transform import Rotation

    got = _track(rig, name, f)
    if got is None:
        return None
    at, turn, size = got
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = Rotation.from_quat(turn).as_matrix(), at
    if sized and len(size):
        out[:3, :3] *= size
    return out


def shape_at(rig: dict, name: str, f: float, kind: str):
    """A curve (``curve``: an anim.curve_path.Path) or a surface (points, triangles) in the scene at character frame ``f``, or None."""
    from ..anim.curve_path import Path
    from .constraints import SHAPES

    got, M = SHAPES.get((rig.get("shapes") or {}).get(name, "")), track_at(rig, name, f)
    if got is None or got[0] != kind or M is None:
        return None
    P = got[1] @ M[:3, :3].T + M[:3, 3]
    return Path.of(P, got[2], **got[3]) if kind == "curve" else (P, got[2])


def _shape(engine, where, name: str, curve: bool):
    """What a curve or surface is made of, seen from its object, and a name for it that changes when it does."""
    from ..core import constraints as CN

    M = where.place(name)
    if M is None:
        return None
    if curve:
        p = CN.curve(where, name)
        got = None if p is None else ("curve", np.asarray(p.points, float), p.closed, dict(p._values))
    else:
        try:
            g = engine.geometry(engine._shape(name)[1], frame=0.0)
            tris = np.asarray(g.triangles()[0], int).reshape(-1, 3)
            got = ("surface", np.asarray(g.P, float), tris) if len(tris) else None
        except (ValueError, KeyError, TypeError, AttributeError, IndexError):
            got = None
    if got is None:
        return None
    A = np.linalg.inv(M)
    P = np.round(got[1] @ A[:3, :3].T + A[:3, 3], 9)
    sign = hashlib.sha1(P.tobytes() + repr([x if not isinstance(x, np.ndarray) else x.tobytes() for x in got[2:]]).encode()).hexdigest()[:16]
    return sign, (got[0], P, *got[2:])


def _keep(sign: str, shape) -> None:
    from .constraints import SHAPES

    SHAPES[sign] = shape
    SHAPES.move_to_end(sign)
    while len(SHAPES) > 64:
        SHAPES.popitem(last=False)


def check(scene, c, lim, limb: str, what: str) -> None:
    """ValueError when ``limb`` of character ``c`` can't follow ``what``."""
    from ..core import attach as AT

    if what == "world":
        return
    mine = limbs(lim)
    if what.startswith(OBJECT):
        name, data = what[len(OBJECT) :], scene.graph
        if name == c.name or data is None or AT.Places(data, scene, 0.0).place(name) is None:
            raise ValueError(f"no object {name!r} with a place in the scene")
        if AT.loops(data, c.name, name):
            raise ValueError(f"{name} hangs on {c.name} itself: let it go first")
        return
    if what not in lim.sk.joints:
        raise ValueError(f"'world', a joint of {c.name}, or 'object:<name>', got {what!r}")
    from .travel import below

    if what in mine[limb] or below(lim, what, mine[limb][0]):
        raise ValueError("a hand or foot can't follow its own limb")
    for other, js in mine.items():
        if what in js or below(lim, what, js[0]):
            rows = (c.rig.get("limbs") or {}).get(other, {}).get("follow", ())
            if any(w in mine[limb] or (w in lim.sk.joints and below(lim, w, mine[limb][0])) for _f, w in rows):
                raise ValueError("they can't follow each other: set the other one to the world first")


def refresh(engine) -> bool:
    """Every character's record of where the things its rig looks at are, as the scene has them now; answers whether that
    changed."""
    people = list(getattr(engine.scene, "characters", ()) or ())
    names = {c.name for c in people}
    chained = any(n.split("|", 1)[0] in names for c in people if c.rig for n in followed(c.rig, c.name))
    changed = False
    for _ in range(len(people) + 1 if chained else 1):  # one who follows another looks again once that one has moved
        if not _refresh(engine, people):
            break
        changed = True
    return changed


def _refresh(engine, people) -> bool:
    from ..core import attach as AT
    from .constraints import every

    scene, changed = engine.scene, False
    for c in people:
        names = followed(c.rig, c.name) if c.rig else []
        tracks, shapes = {}, {}
        if names and scene.graph is not None:
            where = AT.Places(scene.graph, scene, 0.0, getattr(engine, "motion", None))
            s = float(scene.settings.fps) / float(c.fps)
            for name in names:  # one that is gone: the hand stays with the world, the constraint does nothing
                rows = _rows(scene, where, *(name.split("|", 1) if "|" in name else (name, "")), s)
                if rows:
                    tracks[name] = rows
            for _j, x in every(c.rig):
                name = x.get("target", "")
                if name in tracks and (x["type"] in CURVES or x["type"] == "shrinkwrap") and (got := _shape(engine, where, name, x["type"] in CURVES)):
                    shapes[name] = got[0]
                    _keep(*got)
        now = {k: v for k, v in (("tracks", tracks), ("shapes", shapes)) if v}
        if now != {k: c.rig[k] for k in ("tracks", "shapes") if c.rig.get(k)}:
            c.rig = {**{k: v for k, v in c.rig.items() if k not in ("tracks", "shapes")}, **now}
            changed = True
    return changed


def _rows(scene, where, name: str, joint: str, s: float) -> list[list[float]]:
    """Where an object, or a joint of another character, is at each of a character's frames, ``s`` scene frames apart."""
    from scipy.spatial.transform import Rotation

    from ..core import attach as AT
    from .motion import version

    kind = "BONE" if joint else "OBJECT"
    if where.place(name, kind, joint) is None:
        return []
    n = min(int(np.ceil(AT.last_frame(scene, scene.graph, name) / s)), MOST)
    other = next((c for c in scene.characters if c.name == name), None)
    key = None
    if other is not None and not AT.stages((scene.graph.get("props") or {}).get(name)):  # a posed body takes a while, and mostly nothing changed
        key = (name, joint, version(other), other.package, tuple(other.position), json.dumps(other.rig, sort_keys=True), repr((other.layers, other.live)), n, s)
        if key in _JOINTS:
            return _JOINTS[key]
    rows = []
    for f in range(n + 1):
        x, R, size = AT.split(where.at(f * s).place(name, kind, joint))
        row = [*x, *Rotation.from_matrix(R).as_quat()] + ([] if np.allclose(size, 1.0, atol=1e-6) else [*np.broadcast_to(size, 3)])
        rows.append([round(float(v), 7) for v in row])
    if len({len(r) for r in rows}) > 1:
        rows = [r if len(r) == 10 else [*r, 1.0, 1.0, 1.0] for r in rows]
    while len(rows) > 1 and rows[-1] == rows[-2]:
        rows.pop()
    if key is not None:
        _JOINTS[key] = rows
        while len(_JOINTS) > 32:
            _JOINTS.popitem(last=False)
    return rows


__all__ = ["CURVES", "check", "followed", "refresh", "shape_at", "track_at"]
