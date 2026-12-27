# SPDX-License-Identifier: GPL-3.0-or-later
"""What is set on single bones of a character, as ``Character.rig["bones"]`` (docs/POSING.md, "What a bone is made of"):

{joint: {"rotation": false: it doesn't turn with the bone it hangs on, "scale": which of that one's sizes it takes (BC.TAKES),
"deform": false: it moves no skin, and the settings of a bendy bone (rig/bendy.py)}}

A bendy bone's numbers can be keyed: channels ``bendy:<joint>.<setting>``."""

from __future__ import annotations
from typing import Any

import numpy as np

from ..rig import bendy as BB
from ..rig import bone_constraints as BC

KEY, CHANNEL = "bones", "bendy:"
PLAIN = {"rotation": True, "scale": "full", "deform": True, **{k: d for k, (d, _lo, _hi) in BB.SETTINGS.items()}}
NEAR = 0.03  # of a bone's length: a bone that starts this near its end goes on from it


def checked(v) -> dict[str, dict]:
    out = {}
    for j, one in v.items():
        if not isinstance(one, dict) or set(one) - set(PLAIN):
            raise ValueError(f"bone {j}: its settings are {', '.join(PLAIN)}")
        row = {}
        for k, x in one.items():
            if k in ("rotation", "deform"):
                if not isinstance(x, bool):
                    raise ValueError(f"bone {j}: {k} is true or false, got {x!r}")
            elif k == "scale":
                if x not in BC.TAKES:
                    raise ValueError(f"bone {j}: scale is one of {', '.join(BC.TAKES)}, got {x!r}")
            else:
                _d, lo, hi = BB.SETTINGS[k]
                if isinstance(x, bool) or not isinstance(x, int | float) or not lo <= x <= hi or (k == "segments" and x != int(x)):
                    raise ValueError(f"bone {j}: {k} is {'a whole number ' if k == 'segments' else ''}from {lo:g} to {hi:g}, got {x!r}")
                x = int(x) if k == "segments" else float(x)
            if x != PLAIN[k]:
                row[k] = x
        if row:
            out[str(j)] = row
    return out


def takes(rig: dict | None) -> dict[str, tuple[bool, str]]:
    """{joint: (turns with its parent, which of its sizes it takes)} of the bones that don't take everything."""
    got = {j: (x.get("rotation", True), x.get("scale", "full")) for j, x in ((rig or {}).get(KEY) or {}).items()}
    return {j: x for j, x in got.items() if x != (True, "full")}


def still(rig: dict) -> tuple[str, ...]:
    """The bones that move no skin."""
    return tuple(sorted(j for j, x in (rig.get(KEY) or {}).items() if not x.get("deform", True)))


def without(ch, W: np.ndarray, off) -> np.ndarray:
    """The skin shares ``W`` (P, J) with none for the bones ``off``: the other bones of a point share its; a point that had only those goes
    with the nearest bone above that moves skin."""
    names, up = list(ch.skeleton.joints), [int(p) for p in ch.skeleton.parents]
    gone = [names.index(j) for j in off if j in names]
    if not gone:
        return W
    out = W.copy()
    out[:, gone] = 0.0
    left = out.sum(1, keepdims=True)
    bare = left[:, 0] < 1e-6
    for i in gone:
        to = i
        while to in gone and up[to] >= 0:
            to = up[to]
        out[bare, to] += W[bare, i]
    return out / np.maximum(out.sum(1, keepdims=True), 1e-12)


# -- bendy bones ------------------------------------------------------------------------------------------------------
def bendy(rig: dict) -> list[str]:
    return [j for j, x in (rig.get(KEY) or {}).items() if x.get("segments", 1) > 1]


def values_at(c, joint: str, f: float) -> dict:
    """The settings of a bendy bone at character frame ``f``."""
    from ..anim.curve import value_at
    from .drivers import value

    out = {**PLAIN, **c.rig.get(KEY, {}).get(joint, {})}
    for k in BB.KEYED:
        p = f"{CHANNEL}{joint}.{k}"
        v = value(c, p, f)
        if v is None and p in c.channels:
            v = value_at(c.channels[p], f)
        if v is not None:
            _d, lo, hi = BB.SETTINGS[k]
            out[k] = min(max(float(v), lo), hi)
    return out


def _next_to(B: BC.Bones, i: int) -> tuple[int | None, int | None]:
    """(the bone that ends where bone ``i`` starts, the one that goes on where it ends)."""
    at = B.rest[:, :3, 3]
    ends = at + B.rest[:, :3, 1] * B.lengths[:, None]
    before, p = None, B.parents[i]
    while p >= 0 and before is None:
        if B.lengths[p] > 1e-6 and np.linalg.norm(ends[p] - at[i]) < NEAR * B.lengths[p]:
            before = p
        p = B.parents[p]
    after = [k for k in _under(B, i) if B.lengths[k] > 1e-6 and np.linalg.norm(at[k] - ends[i]) < NEAR * B.lengths[i]]
    return before, max(after, key=lambda k: B.lengths[k]) if after else None


def _under(B: BC.Bones, i: int) -> list[int]:
    out, todo = [], list(B.kids[i])
    while todo:
        k = todo.pop()
        out.append(k)
        todo += B.kids[k]
    return out


def _along(B: BC.Bones, i: int, after: int | None) -> list[int]:
    """Bone ``i`` and those lying inside it (a forearm's twist): their skin bends with it."""
    a, y, long = B.rest[i, :3, 3], B.rest[i, :3, 1], B.lengths[i]
    beyond = set() if after is None else {after, *_under(B, after)}
    out = [i]
    for k in _under(B, i):
        d = B.rest[k, :3, 3] - a
        s = float(d @ y)
        if k not in beyond and -1e-6 <= s < 0.98 * long and np.linalg.norm(d - s * y) < 0.05 * long:
            out.append(k)
    return out


def bent(c, ch, world, t: float) -> np.ndarray | None:
    """(n, 3) how far the bendy bones move each skin point from where the straight ones, posed at ``world``, have it; None without any."""
    names = bendy(getattr(c, "rig", None) or {})
    if not names or ch.body.joint_indices is None:
        return None
    from ..solvers.character import rig_limits
    from .constraints import bones_of

    lim = rig_limits(c.package, c.limits)
    if lim is None or list(lim.sk.joints) != list(ch.skeleton.joints):
        return None
    B, world, bind = bones_of(lim, c.rig), np.asarray(world, float), np.asarray(lim.bind, float)
    pose = world @ np.linalg.inv(bind) @ B.rest
    x, ji, w = np.asarray(ch.body.points, float), np.asarray(ch.body.joint_indices), np.asarray(ch.body.joint_weights, float)
    skin = world @ np.linalg.inv(bind)
    out = np.zeros_like(x)
    f = t * float(c.fps)
    soft = {B.at[j] for j in names if j in B.at}
    for i in soft:
        v, long = values_at(c, B.names[i], f), float(B.lengths[i])
        if long < 1e-6:
            continue
        before, after = _next_to(B, i)
        ends = []
        for M, own in ((B.rest, {"segments": v["segments"]}), (pose, v)):
            back = np.linalg.inv(M[i])
            near = []
            for k, far in ((before, 0.0), (after, 1.0)):
                m: Any = None if k is None else back @ M[k]
                near.append(None if k is None else BB.Beside(m[:3, 3] + far * m[:3, 1] * B.lengths[k], BC.turn_of(m), k in soft))
            ends.append(BB.pieces(long, own, *near))
        move = pose[i] @ ends[1] @ np.linalg.inv(ends[0]) @ np.linalg.inv(pose[i])  # of the straight skin, one for each end of a piece
        mine = np.isin(ji, _along(B, i, after)) & (w > 0)
        at = np.flatnonzero(mine.any(1))
        s, part = BB.shares((x[at] - B.rest[i, :3, 3]) @ B.rest[i, :3, 1], long, int(v["segments"]))
        G = move[s] * (1 - part)[:, None, None] + move[s + 1] * part[:, None, None]
        K = np.einsum("nk,nkab->nab", w[at] * mine[at], skin[ji[at]])
        p = np.einsum("nab,nb->na", K, np.c_[x[at], np.ones(len(at))])  # its share of each point: (n, 4)
        out[at] += (np.einsum("nab,nb->na", G, p) - p)[:, :3]
    return out




__all__ = ["CHANNEL", "KEY", "PLAIN", "bendy", "bent", "checked", "still", "takes", "values_at", "without"]
