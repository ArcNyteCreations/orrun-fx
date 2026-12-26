# SPDX-License-Identifier: GPL-3.0-or-later
"""The collarbone rises with the arm.

Raise an arm to the side and the shoulder goes up with it: a rig whose collarbone stays down pinches the
shoulder's muscles against the blade. A skeleton with ``collar`` > 0 turns each collarbone up by that share of
the arm's raise. The arm keeps the turn it was posed with and moves along with the shoulder. Arms at rest or lower
change nothing.

Every place that places joints asks ``Skeleton.settle``, so the app, the reach (IK) and the flesh agree on where a
hand is. Joint limits stay as they are: they are read on the pose as it was set."""

from __future__ import annotations

import numpy as np

SHARE = 0.146  # of the arm's raise past EASE / 2: 14 degrees for an arm raised by 106
EASE = 20.0  # [degrees] over which it sets in
ON = True  # False: no collarbone rises by itself, whatever a character says


class Arm:
    def __init__(self, joints, parents, bind, side: str):
        names, bind = list(joints), np.asarray(bind, float)
        self.c, self.u, e = (names.index(f"{side}_{n}") for n in ("clavicle", "uparm", "lowarm"))
        chest = bind[parents[self.c], :3, :3].T
        along = bind[self.u, :3, 3] - bind[self.c, :3, 3]
        axis = np.cross(along, (0.0, 0.0, 1.0))
        self.axis = chest @ axis / np.linalg.norm(axis)  # all in the chest's frame
        self.up = chest @ (0.0, 0.0, 1.0)
        way = bind[e, :3, 3] - bind[self.u, :3, 3]
        way /= np.linalg.norm(way)
        self.way = bind[self.u, :3, :3].T @ way  # in the upper arm's own frame
        self.still = chest @ bind[self.c, :3, :3]  # the raise is the arm's own: a shrug adds nothing to itself
        self.rest = np.degrees(np.arccos(np.clip(-way[2], -1, 1)))  # 0: hanging straight down


def arms(sk) -> list[Arm]:
    """The arms of a skeleton that raises its collarbones, found once; none for any other."""
    if not (ON and getattr(sk, "collar", 0.0)):
        return []
    key = (np.asarray(sk.bind).tobytes(), tuple(sk.parents))
    memo = sk.__dict__.get("_collar_arms")
    if memo is None or memo[0] != key:
        have = set(sk.joints)
        sides = [s for s in "lr" if {f"{s}_clavicle", f"{s}_uparm", f"{s}_lowarm"} <= have]
        memo = (key, [Arm(sk.joints, sk.parents, sk.bind, s) for s in sides])
        sk.__dict__["_collar_arms"] = memo
    return memo[1]


def lift(deg, share: float):
    """How far the collarbone turns [degrees] for an arm raised by ``deg`` from rest."""
    d = np.maximum(deg, 0.0)
    return share * np.where(d < EASE, d * d / (2 * EASE), d - EASE / 2)


def raised(sk, R):
    """Parent-relative turns (..., J, 3, 3) of a pose with its collarbones raised; ``R`` itself when none is."""
    found = arms(sk)
    if not found:
        return R
    R = np.array(R, float)
    for a in found:
        C, U = R[..., a.c, :, :], R[..., a.u, :, :]
        way = U @ a.way @ a.still.T
        by = np.radians(lift(np.degrees(np.arccos(np.clip(-(way @ a.up), -1, 1))) - a.rest, sk.collar))[..., None, None]
        if by.max(initial=0.0) < 1e-9:
            continue  # arms down: the very same turns
        x, y, z = a.axis
        K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        up = (np.eye(3) + np.sin(by) * K + (1 - np.cos(by)) * (K @ K)) @ C
        R[..., a.u, :, :] = np.swapaxes(up, -1, -2) @ C @ U
        R[..., a.c, :, :] = up
    return R
