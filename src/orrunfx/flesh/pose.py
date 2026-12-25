# SPDX-License-Identifier: GPL-3.0-or-later
"""Where a character's real bones are when its rig is posed.

The rig's joints were guessed from the skin and sit up to 30 mm from the real ones, so bones that only copied them would
leave their sockets. Here every bone turns in its own joint, and each limb bone is aimed at where the rig puts its far end:
hands and feet stay where the animator put them, and the elbow or knee gives a little to meet them (``GIVE``).
The rig has no shoulder blade; it follows the arm."""

from __future__ import annotations

import numpy as np

from .elbow import middle
from .shapes import PARTS

DRIVER = {"pelvis": "root", "loin": "c_spine1", "chest": "c_spine3", "neck": "c_neck", "skull": "c_head"}
_LIMB = {"clavicle": "clavicle", "humerus": "uparm", "forearm": "lowarm", "hand": "wrist", "thigh": "upleg", "shank": "lowleg", "foot": "foot"}
DRIVER |= {f"{s} {p}": f"{s[0]}_{j}" for s in ("left", "right") for p, j in _LIMB.items()}
BLADE, COLLAR = 1 / 3, 0.2  # share of an arm's raise the shoulder blade turns, and the collarbone lifts
# The real shoulder and elbow turn elsewhere than the rig's, so a forearm that keeps to the rig's elbow ends up to 37 mm inside
# the hand and crushes the muscles' ends at the wrist. The elbow gives this share of the way to where it ends at the hand: all
# of the way bends a straight arm up to 25 degrees more than the animator did, half of it 19.
GIVE = 0.5


def rot(axis, a) -> np.ndarray:
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def aim(a, b) -> np.ndarray:
    """The smallest turn that takes direction a to direction b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / max(1 + c, 1e-6)


def _raise(d) -> float:
    """How far an arm along ``d`` stands up from hanging straight down [rad]."""
    return float(np.arctan2(np.hypot(d[0], d[1]), -d[2]))


def hinge_at(top, far, near, upper: float, lower: float) -> np.ndarray:
    """Where the elbow (knee) goes between the shoulder ``top`` and the wrist ``far``, for bones ``upper`` and ``lower`` long:
    as close as they allow to ``near``, where the rig has it."""
    d = far - top
    D = np.linalg.norm(d)
    u = d / D
    side = (near - top) - ((near - top) @ u) * u
    D = np.clip(D, abs(upper - lower) + 1e-4, upper + lower - 1e-6)
    x = (D * D + upper**2 - lower**2) / (2 * D)
    return top + x * u + np.sqrt(max(upper**2 - x * x, 0.0)) * side / max(np.linalg.norm(side), 1e-9)


def _end(v, side_of, length: float):
    """Middle of the last ``length`` [m] of a long bone, at the end farther from ``side_of``."""
    axis = np.linalg.svd(v - v.mean(0), full_matrices=False)[2][0]
    t = (v - side_of) @ axis
    t = t if t[np.argmax(np.abs(t))] > 0 else -t
    e = v[t > t.max() - length]
    return 0.5 * (e.min(0) + e.max(0))


def _roller(v, mid, down, back, near: float = 0.06) -> np.ndarray:
    """The axis a hinge joint turns about, as a point: the middle of the round, seen from the side, on which the other bone
    rolls at the lower end of a thigh bone (``v`` its points, ``mid`` its lower end). Turned about the middle of the whole
    end instead, a bent shin sinks 13 mm into the thigh and crushes what lies in the hollow of the knee."""
    down = down / np.linalg.norm(down)
    back = back - (back @ down) * down
    back = back / np.linalg.norm(back)
    a = np.radians(np.arange(-10.0, 71.0, 5.0))  # from straight back to well under: what the shin rolls over
    look = np.stack([np.cos(a), np.sin(a)], 1)
    far = ((v[np.linalg.norm(v - mid, axis=1) < near] - mid) @ (look @ np.stack([back, down])).T).max(0)  # how far it reaches each way
    c = np.linalg.lstsq(np.c_[look, np.ones(len(a))], far, rcond=None)[0]
    return mid + c[0] * back + c[1] * down


class BonePose:
    def __init__(self, shapes, joints, bind, balls):
        """``shapes``: the fitted bones; ``joints``, ``bind``: the character's rig; ``balls``: part -> centre of its round end."""
        names = [str(n) for n in joints]
        self.inv = np.linalg.inv(np.asarray(bind, float))
        self.of = {p: names.index(j) for p, j in DRIVER.items()}
        at = lambda j: np.asarray(bind, float)[names.index(j), :3, 3]  # noqa: E731
        v = lambda n: np.asarray(shapes[n][0], float)  # noqa: E731
        self.side = {}
        for s in ("left", "right"):
            S, sign = s.title(), 1.0 if s == "left" else -1.0
            cl, sc = v(f"{S} clavicle"), v(f"{S} scapula")
            o = sign * cl[:, 0]
            blade = sc[sc[:, 2] < sc[:, 2].min() + 0.6 * np.ptp(sc[:, 2])]
            flat = np.linalg.svd(blade - blade.mean(0), full_matrices=False)[2][2]
            ball, hip = np.asarray(balls[f"{s} humerus"])[:3], np.asarray(balls[f"{s} thigh"])[:3]
            thigh = v(f"{S} femur")
            knee = _end(thigh, hip, 0.04)
            self.side[s] = {
                "sign": sign, "inner": cl[o < o.min() + 0.012].mean(0), "outer": cl[o > o.max() - 0.012].mean(0), "flat": flat * np.sign(flat[1]),
                "ball": ball, "elbow": middle(s, v(f"{S} humerus")), "wrist": at(f"{s[0]}_wrist"),
                "hip": hip, "knee": _roller(thigh, knee, knee - hip, np.array([0.0, 1.0, 0.0])), "ankle": at(f"{s[0]}_foot")}

    def __call__(self, world) -> dict:
        """part -> (turn, shift) from rest, for the rig's joint matrices ``world`` (J, 4, 4)."""
        D = np.asarray(world, float) @ self.inv
        rig = {p: (D[j, :3, :3], D[j, :3, 3]) for p, j in self.of.items()}
        out = {p: rig[p] for p in ("pelvis", "loin", "chest", "neck", "skull")}
        for s, k in self.side.items():
            sign, (Rc, tc) = k["sign"], rig["chest"]
            up = _raise(Rc.T @ rig[f"{s} humerus"][0] @ (k["elbow"] - k["ball"])) - _raise(k["elbow"] - k["ball"])
            # the collarbone turns as the rig says, and lifts on with the arm where the rig left it down
            Rk, d = Rc.T @ rig[f"{s} clavicle"][0], k["outer"] - k["inner"]
            own = _raise(Rk @ d) - _raise(d)
            more = COLLAR * up - own
            if more * up <= 0:
                more = 0.0
            Rk = Rc @ rot((0.0, 1.0, 0.0), -sign * more) @ Rk
            inner = Rc @ k["inner"] + tc
            out[f"{s} clavicle"] = (Rk, inner - Rk @ k["inner"])
            outer = inner + Rk @ d
            Rs = Rc @ rot(k["flat"], -sign * BLADE * up)
            out[f"{s} scapula"] = (Rs, outer - Rs @ k["outer"])
            for a, top, b, end, far, last, start in (("humerus", "ball", "forearm", "elbow", "wrist", "hand", out[f"{s} scapula"]),
                                                     ("thigh", "hip", "shank", "knee", "ankle", "foot", out["pelvis"])):
                p0 = start[0] @ k[top] + start[1]
                goal, reach = (rig[f"{s} {p}"][0] @ k[j] + rig[f"{s} {p}"][1] for p, j in ((a, end), (last, far)))
                upper, lower = np.linalg.norm(k[end] - k[top]), np.linalg.norm(k[far] - k[end])
                keep = p0 + upper * (goal - p0) / np.linalg.norm(goal - p0)
                goal = keep + GIVE * (hinge_at(p0, reach, goal, upper, lower) - keep)
                p1 = self._bone(out, rig, f"{s} {a}", k[top], k[end], p0, goal)
                self._bone(out, rig, f"{s} {b}", k[end], k[far], p1, reach)
                out[f"{s} {last}"] = rig[f"{s} {last}"]
        return out

    @staticmethod
    def _bone(out, rig, part, a, b, at, goal):
        """A limb bone from joint a to joint b, its a end put at ``at`` and its b end aimed at ``goal``."""
        R = rig[part][0]
        R = aim(R @ (b - a), goal - at) @ R
        out[part] = (R, at - R @ a)
        return at + R @ (b - a)


def carried(x, carry, pose) -> np.ndarray:
    """Points as the bones carry them (``carry``: share of every part)."""
    out = np.zeros_like(x)
    for i, p in enumerate(PARTS):
        w = carry[:, i, None]
        if w.any():
            R, t = pose[p]
            out += w * (x @ R.T + t)
    return out
