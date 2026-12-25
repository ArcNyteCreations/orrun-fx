# SPDX-License-Identifier: GPL-3.0-or-later
"""The elbow as a joint. The upper arm's bone ends in a roller that the ulna's notch grips, so the two can only turn about
the roller's own axis. Bones fitted one by one, or turned about any other point, go into each other there."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .atlas import atlas
from .geom import thin

# (middle of the roller [m], the line it turns about) in the atlas: the line about which its forearm bends from 10 degrees past
# straight to 140 degrees and no bone enters another (scripts/flesh_atlas/elbow_axis.py)
AXIS = {"left": ((0.20722, -0.07240, 1.12315), (0.959, 0.070, 0.274)), "right": ((-0.20760, -0.07245, 1.12368), (0.952, -0.085, -0.296))}
ROLLER = 0.0105  # [m] its radius
BENDS = np.radians((-22.0, 130.0))  # from the atlas' arm, which is bent by 14 degrees; from -20 on the bones start to meet
CARRY = np.radians(10.0)  # how much more, or less, it may lean out from the upper arm: people differ by about this
ROLL = np.radians(70.0)  # how much more, or less, than the atlas' a forearm may be turned
HEAD = 0.04  # [m] the top of the upper arm's bone, round its ball
WRIST = 4.0  # how much more the wrist end of the forearm counts than the elbow end
SPACING = 0.008  # [m] between the points of a bone that say where it goes


@dataclass
class Hinge:
    at: np.ndarray  # middle of the roller, in the atlas
    axis: np.ndarray  # it turns about this line; to the body's left
    head: np.ndarray  # the radius turns on the ulna about the line from here (its round head) ...
    foot: np.ndarray  # ... to here (the ulna's far end)


@lru_cache(maxsize=2)
def hinge(side: str) -> Hinge:
    """The elbow of the atlas. ``side``: "left" or "right"."""
    ulna, radius = (atlas().shapes[f"{side.title()} {b}"] for b in ("ulna", "radius"))
    at, axis = (np.array(k) for k in AXIS[side])
    top, low = radius[0][radius[0][:, 2] > radius[0][:, 2].max() - 0.008], ulna[0][ulna[0][:, 2] < ulna[0][:, 2].min() + 0.012]
    return Hinge(at, axis / np.linalg.norm(axis), *(0.5 * (q.min(0) + q.max(0)) for q in (top, low)))


def _moved(a, b) -> np.ndarray:
    """(4, 3): what takes the points a to b, one fixed shape turned, moved and sized."""
    return np.linalg.lstsq(np.c_[a, np.ones(len(a))], b, rcond=None)[0]


def middle(side: str, humerus) -> np.ndarray:
    """Middle of the elbow's roller on a fitted upper arm bone (its points, in the atlas' order)."""
    return np.r_[hinge(side).at, 1.0] @ _moved(atlas().shapes[f"{side.title()} humerus"][0], np.asarray(humerus, float))


def _about(p, at, turn) -> np.ndarray:
    return (p - at) @ Rotation.from_rotvec(turn).as_matrix().T + at


def fit_arm(side: str, goal: dict) -> dict:
    """The arm's three bones laid as near as a real elbow lets them to ``goal`` (bone -> its atlas points, moved). The upper
    arm's bone goes where it goes alone, turned about its own length if that suits the forearm; the forearm's two, in a size of
    their own, are bent about its roller, and the radius turned on the ulna. Returns bone -> (points, size against the atlas)."""
    from .fit import whole

    h = hinge(side)
    names = [f"{side.title()} {b}" for b in ("humerus", "ulna", "radius")]
    rest = [atlas().shapes[n][0] for n in names]
    alone, size = whole(rest[0], goal[names[0]])
    M = _moved(rest[0], alone)
    put = lambda p: np.c_[p, np.ones(len(p))] @ M  # noqa: E731
    up = rest[0][:, 2]
    roller, ball = put(np.stack([h.at, rest[0][up > up.max() - HEAD].mean(0)]))
    long, spin = roller - ball, h.foot - h.head
    back = np.cross(h.axis, h.foot - h.at)
    long, spin, back = (v / np.linalg.norm(v) for v in (long, spin, back))
    lean = np.cross(h.axis, spin)
    lean /= np.linalg.norm(lean)

    def lay(k, pts):
        bent, own, rolled, twist, out = k
        done = []
        for i, p in enumerate(pts):
            if i == 2:
                p = _about(p, h.foot, rolled * spin)
            if i:  # a smaller notch sits a little farther back, or its tip goes into the upper arm's bone
                p = _about(p, h.at, out * lean)
                p = _about(h.at + own * (p - h.at) + max(1 - own, 0.0) * ROLLER * back, h.at, -bent * h.axis)
            done.append(_about(put(p), roller, twist * long))
        return done

    pick = [thin(goal[n], SPACING) for n in names]
    some, to = [p[i] for p, i in zip(rest, pick, strict=True)], [goal[n][i] for n, i in zip(names, pick, strict=True)]
    # the wrist counts most: there is little room between bone and skin, and an error at the elbow grows on the way there
    far = [1 + (WRIST - 1) * np.clip((p - h.at) @ spin / np.linalg.norm(h.foot - h.at), 0, 1)[:, None] ** 2 * (i > 0) for i, p in enumerate(some)]
    k = least_squares(lambda k: np.concatenate([(w * (a - b)).ravel() for w, a, b in zip(far, lay(k, some), to, strict=True)]), [0.3, 1.0, 0.0, 0.0, 0.0],
                      bounds=([BENDS[0], 0.7, -ROLL, -1.0, -CARRY], [BENDS[1], 1.4, ROLL, 1.0, CARRY])).x
    return {n: (p, float(size * (k[1] if i else 1.0))) for i, (n, p) in enumerate(zip(names, lay(k, rest), strict=True))}


def sits(bones: dict, points, faces, joints, bind) -> dict:
    """How the forearms (``bones``: name -> points) lie in the skin of a body at rest. side -> (how far the radius or the ulna sticks
    out of it [mm], how far the radius is turned from the thumb's side at the wrist [degrees])."""
    from scipy.spatial import KDTree

    from .geom import inside, sample

    names, at, out = list(joints), np.asarray(bind, float)[:, :3, 3], {}
    skin = KDTree(sample((points, faces), 200000))
    for side in ("left", "right"):
        r, u = (np.asarray(bones[f"{side.title()} {b}"], float) for b in ("radius", "ulna"))
        joint = lambda n, s=side[0]: at[names.index(f"{s}_{n}")]  # noqa: E731
        d = joint("wrist") - joint("lowarm")
        d /= np.linalg.norm(d)
        flat = lambda v, d=d: v - (v @ d) * d  # noqa: E731
        low = lambda v, d=d: v[v @ d > np.quantile(v @ d, 0.9)].mean(0)  # noqa: E731
        a, b = flat(low(r) - low(u)), flat(joint("index1") - joint("pinky1"))
        both = np.concatenate([r, u])
        bare = both[~inside((points, faces), both)]
        out[side] = (round(1e3 * float(skin.query(bare)[0].max(initial=0.0)), 1), round(float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b))), 1))
    return out
