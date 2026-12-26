# SPDX-License-Identifier: GPL-3.0-or-later
"""How an arm or a leg goes from one key to the next (``Character.rig["limbs"]``, character/rig_settings.py).

Turned (the usual), each joint turns from its key to the next, and the hand swings in an arc on the body it hangs from. Dragged, the hand
or foot itself goes straight from where the one key has it to where the next has it, with the way it faces, whatever the body does
meanwhile: a hand on a table stays on the table. That is what Blender's IK and FK arms are for. Both ways play exactly the keys at
the keys, so switching never moves anything at the frame it is done."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from .rig_settings import limbs, way_at

SNAP = 1e-3  # frames
_ENDS: OrderedDict = OrderedDict()  # (body, keys, limb, key frame) -> where the hand or foot is there and how it faces
KEPT = 1024


def _keys(c, joints) -> list[float]:
    """The frames of the keys that say something about ``joints`` (all of them for whole poses)."""
    own = [k.time * c.fps for k in c.keys if c.blend in ("limits", "euler") or any(j in k.pose for j in joints)]
    return sorted(own)


def _root(c, f: float):
    """(turn, place) of the body at frame ``f``, before layers."""
    from ..solvers.character import root_matrix
    from .motion import played_root, without_layers

    m = root_matrix(played_root(without_layers(c), f / c.fps) or (0.0,) * 4)
    return m[:3, :3], m[:3, 3]


def _end(c, lim, limb: str, joints, f: float):
    """(turn, place) in the scene (less the character's position) of the limb's end as the keys have it at frame ``f``."""
    from ..solvers.character import base_pose_at, pose_dofs
    from .motion import _body_of, version

    key = (_body_of(c, lim), version(c), c.blend, limb, round(f, 4))
    got = _ENDS.pop(key, None)
    if got is None:
        R, t = lim.world(np.asarray(pose_dofs(lim, base_pose_at(c, f / c.fps, lim)), float).reshape(1, -1))
        j = lim.sk.index(joints[-1])
        B, p = _root(c, f)
        got = B @ R[0, j], B @ t[0, j] + p
    _ENDS[key] = got
    while len(_ENDS) > KEPT:
        _ENDS.popitem(last=False)
    return got


def carried(c, f: float, lim, euler: dict) -> dict:
    """``euler`` (what plays at frame ``f``) with every dragged limb's end on its straight way."""
    from ..solvers.character import pose_dofs
    from .controls import turn_free
    from .core.rig import control
    from .motion import _ease, _slerp

    q = None
    for limb, joints in limbs(lim).items():
        if limb not in c.rig["limbs"]:
            continue
        frames = _keys(c, joints)
        before, after = [x for x in frames if x < f - SNAP], [x for x in frames if x > f + SNAP]
        if not before or not after or any(abs(x - f) <= SNAP for x in frames):
            continue
        a, b = before[-1], after[0]
        if way_at(c.rig, limb, a) != "drag":
            continue
        if q is None:
            q = np.asarray(pose_dofs(lim, euler), float).reshape(-1)
        (Ra, pa), (Rb, pb) = _end(c, lim, limb, joints, a), _end(c, lim, limb, joints, b)
        w = _ease((f - a) / (b - a))
        B, p = _root(c, f)
        to = B.T @ ((1.0 - w) * pa + w * pb - p)
        q = reach(lim, q, joints, to, B.T @ _slerp(Ra, Rb, w), control, turn_free)
    if q is None:
        return euler
    e = control.euler_of(lim, q)
    mine = {j for limb, js in limbs(lim).items() if limb in c.rig["limbs"] for j in js}
    return {**euler, **{j: np.asarray(e.get(j, (0.0, 0.0, 0.0)), float) for j in mine}}


def reach(lim, q, joints, to, facing, control=None, turn_free=None) -> np.ndarray:
    """``q`` with a limb's end at ``to`` and turned as ``facing`` (3x3), both in the skeleton's space; out of reach, as near as the
    straight limb gets."""
    if control is None:
        from .controls import turn_free
        from .core.rig import control
    q = control.solve(lim, [control.Goal(joints[-1], tuple(float(x) for x in to), chain=2)], q, iters=24, starts=0).q
    R = lim.world(np.asarray(q)[None])[0][0, lim.sk.index(joints[-1])]
    return turn_free(lim, q, joints[-1], np.asarray(facing) @ R.T)
