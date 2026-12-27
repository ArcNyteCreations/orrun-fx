# SPDX-License-Identifier: GPL-3.0-or-later
"""Shapes of a character's skin that the animator adds (docs/POSING.md, "Shapes and drivers"): Blender's shape keys on a body.

``Character.rig["skin_shapes"]`` is {name: {``points``: of the body, ``data``: the points that move and how far, at rest}}. The channel
"shape:<name>" says how much of it shows (0 to 1, a little past both ends is fine); keys, layers and drivers move it. A shape is carried
by the bones like the skin itself, on top of the simulated flesh, and clothes lie over it."""

from __future__ import annotations

import base64
import binascii
import zlib
from collections import OrderedDict

import numpy as np

KEY = "skin_shapes"
CHANNEL = "shape:"
LEAST, MOST = -2.0, 2.0
SMALL = 1e-6  # metres
MANY = 128
SIDES = ("all", "front", "back", "outside", "inside", "up", "down")
_READ: OrderedDict = OrderedDict()


def packed(d: np.ndarray) -> dict:
    """The moves ``d`` (n, 3) of every skin point as they are kept."""
    at = np.flatnonzero(np.abs(d).max(1) > SMALL)
    raw = at.astype("<u4").tobytes() + d[at].astype("<f4").tobytes()
    return {"points": len(d), "data": base64.b64encode(zlib.compress(raw, 6)).decode()}


def unpacked(kept: dict) -> tuple[np.ndarray, np.ndarray]:
    """(points that move, (n, 3) how far)."""
    got = _READ.get(kept["data"])
    if got is None:
        raw = zlib.decompress(base64.b64decode(kept["data"], validate=True))
        n, left = divmod(len(raw), 16)
        if left:
            raise ValueError("rig skin_shapes: a shape is cut short")
        got = np.frombuffer(raw, "<u4", n).astype(np.int64), np.frombuffer(raw, "<f4", 3 * n, 4 * n).reshape(n, 3).astype(float)
        _READ[kept["data"]] = got
        while len(_READ) > MANY:
            _READ.popitem(last=False)
    return got


def checked(v) -> dict:
    if not isinstance(v, dict) or len(v) > MANY:
        raise ValueError(f"rig skin_shapes: at most {MANY} by name")
    out = {}
    for name, one in v.items():
        if not str(name).strip() or len(str(name)) > 64 or not isinstance(one, dict) or set(one) != {"points", "data"}:
            raise ValueError(f"rig skin_shapes {name!r}: {{points, data}}, as skin_shape_add writes them")
        kept = {"points": int(one["points"]), "data": str(one["data"])}
        try:
            at, d = unpacked(kept)
        except (binascii.Error, zlib.error) as e:
            raise ValueError(f"rig skin_shapes {name!r} can't be read ({e})") from None
        if len(at) and at.max() >= kept["points"] or not np.isfinite(d).all():
            raise ValueError(f"rig skin_shapes {name!r}: a point the body doesn't have")
        out[str(name)] = kept
    return out


def amount(c, name: str, t: float) -> float:
    """How much of a shape shows at ``t`` seconds: its driver or its keys, then the layers."""
    from ..anim import layers as AL
    from ..anim.curve import value_at
    from .drivers import value

    f, p = float(t) * float(c.fps), CHANNEL + name
    v = value(c, p, f)
    if v is None:
        v = float(value_at(c.channels[p], f)) if p in c.channels else 0.0
    a, b = AL.affine(c.layers, p, f)
    return min(max(a * v + b, LEAST), MOST)


def rest_moves(c, n: int, t: float) -> np.ndarray | None:
    """(n, 3) how far the shapes and the bendy bones move each skin point of the body at rest; None when none shows."""
    out = None
    for name, kept in (c.rig.get(KEY) or {}).items():
        if kept["points"] == n and abs(w := amount(c, name, t)) > 1e-6:
            out = np.zeros((n, 3)) if out is None else out
            at, d = unpacked(kept)
            out[at] += w * d
    return out


def turns(ch, world) -> np.ndarray:
    """(n, 3, 3) what the bones posed at ``world`` do to a move of each skin point at rest."""
    ji, w = np.asarray(ch.body.joint_indices), np.asarray(ch.body.joint_weights, float)
    R = np.asarray(world, float)[:, :3, :3] @ np.linalg.inv(np.asarray(ch.skeleton.bind, float))[:, :3, :3]
    return np.einsum("nk,nkab->nab", w, R[ji])


def moves(c, ch, world, t: float) -> np.ndarray | None:
    """(n, 3) how far the shapes move each skin point of the body posed at ``world``; None when they don't."""
    from .bone_settings import bent

    bend = bent(c, ch, world, t)
    if not (c.rig or {}).get(KEY) or ch.body.joint_indices is None:
        return bend
    d = rest_moves(c, len(ch.body.points), t)
    if d is None:
        return bend
    d = np.einsum("nab,nb->na", turns(ch, world), d)
    return d if bend is None else d + bend


def on_skin(c, ch, world, t: float) -> np.ndarray | None:
    """What the breath and the shapes do to the skin together."""
    from .breath import skin_moves

    got = [d for d in (skin_moves(c, ch, world, t), moves(c, ch, world, t)) if d is not None]
    return None if not got else got[0] if len(got) == 1 else got[0] + got[1]


# -- making one --------------------------------------------------------------------------------------------------------
def bulge(ch, joint: str, push: float, radius: float, side: str = "all", along: float = 0.5) -> np.ndarray:
    """The skin around a bone pushed out by ``push`` metres (in, below 0), fading over ``radius`` metres. ``along``: where on the bone
    (0 at its joint, 1 at the next); ``side``: of the body the skin there must face."""
    from . import weights as W
    from .controls import bare

    net = W.net_of(ch)
    i = net.bone(joint)
    a = net.at[i]
    line = net.tip(i) - a
    long = max(float(np.linalg.norm(line)), 1e-9)
    s = (net.x - a) @ line / long  # metres along the bone
    share = W.dense(ch.body, len(net.joints))[:, net.section(joint)].sum(1)
    k = np.clip(1 - ((s - along * long) / max(radius, 1e-6)) ** 2, 0, 1) ** 2 * np.clip(2 * share, 0, 1)
    N = _normals(net)
    if side != "all":
        out = -1.0 if bare(joint)[0] == "r" else 1.0
        way = {"front": (0, -1, 0), "back": (0, 1, 0), "outside": (out, 0, 0), "inside": (-out, 0, 0), "up": (0, 0, 1), "down": (0, 0, -1)}[side]
        k = k * np.clip(N @ np.asarray(way, float), 0, 1)
    return push * k[:, None] * N


def _normals(net) -> np.ndarray:
    x, tris = net.x, net.one[net.faces]
    n = np.cross(x[net.faces[:, 1]] - x[net.faces[:, 0]], x[net.faces[:, 2]] - x[net.faces[:, 0]])
    out = np.zeros((len(net.first), 3))
    for k in range(3):
        np.add.at(out, tris[:, k], n)
    return (out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12))[net.one]


def from_posed(ch, world, points: np.ndarray, posed: np.ndarray) -> np.ndarray:
    """The moves at rest that bring the skin ``posed`` at ``world`` to ``points``: a shape modelled on the body in a pose."""
    return np.linalg.solve(turns(ch, world), (points - posed)[..., None])[..., 0]


__all__ = ["CHANNEL", "KEY", "SIDES", "amount", "bulge", "checked", "from_posed", "moves", "on_skin", "packed", "rest_moves", "unpacked"]
