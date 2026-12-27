# SPDX-License-Identifier: GPL-3.0-or-later
"""The controls an animator moves a body with: what each joint is called, which ones are worth showing, and what hands and
feet do as a whole.

Everything here writes joint angles (``q``, the degrees of freedom of :class:`JointLimits`), so the muscle, bone and fat
simulation follows every control as it follows any pose. The words are for people who have never rigged anything: "Left elbow",
"Bend", "Twist". Any skeleton works: joints that are not on the list are named from their own name."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

SIDES = {"l": "Left", "r": "Right"}
FINGERS = ("index", "middle", "ring", "pinky")
JOINTS = {
    "root": "Hips", "hips": "Hips", "pelvis": "Hips", "c_spine0": "Lower back", "c_spine1": "Middle back", "c_spine2": "Upper back", "c_spine3": "Chest", "c_neck": "Neck", "c_head": "Head", "c_jaw": "Jaw",
    "clavicle": "collarbone", "uparm": "shoulder", "lowarm": "elbow", "wrist": "hand", "upleg": "hip", "lowleg": "knee", "talocrural": "foot", "subtalar": "foot, sideways", "ball": "toes",
    "thumb1": "thumb, base", "thumb2": "thumb, middle", "thumb3": "thumb, tip",
    **{f"{f}{k}": f"{'little' if f == 'pinky' else f} finger, {w}" for f in FINGERS for k, w in (("1", "base"), ("2", "middle"), ("3", "tip"))},
    # the ready creatures' joints (character/core/rig/plans.py)
    "waist": "Waist", "torso": "Middle of the back", "upperchest": "Upper chest", "prothorax": "Front of the chest", "upperarm": "shoulder", "lowerarm": "elbow", "thigh": "hip", "shin": "knee", "foot": "foot", "toe": "toes",
    "scapula": "shoulder blade", "shoulder": "front shoulder", "elbow": "front elbow", "carpus": "front wrist", "forepaw": "front paw", "hip": "back hip", "stifle": "back knee", "hock": "back heel", "hindpaw": "back paw",
    "wingroot": "wing, root", "wing": "wing, shoulder", "wingfore": "wing, elbow", "winghand": "wing, wrist",
    **{f"{b}_{w}": f"{said} leg, {part}" for w, said in (("front", "front"), ("mid", "middle"), ("hind", "back")) for b, part in (("coxa", "root"), ("femur", "hip"), ("tibia", "knee"), ("tarsus", "foot"))},
}  # fmt: skip
# degree of freedom -> (its name, what the low end is, what the high end is); a joint's own words come first
TURNS = {
    "root.tilt": ("Lean forward", "back", "forward"), "root.side_tilt": ("Lean sideways", "right", "left"), "root.turn": ("Turn", "right", "left"),
    "c_neck.flexion": ("Nod", "up", "down"), "c_head.flexion": ("Nod", "up", "down"), "lateral_flexion": ("Tilt sideways", "right", "left"), "rotation": ("Turn", "right", "left"),
    "depression": ("Open", "shut", "open"), "elevation": ("Raise", "down", "up"), "protraction": ("Forward", "back", "forward"),
    "uparm.flexion": ("Swing", "back", "forward"), "uparm.abduction": ("Raise sideways", "in", "out"), "internal_rotation": ("Twist", "out", "in"),
    "lowarm.flexion": ("Bend", "straight", "bent"), "pronation": ("Turn the palm", "up", "down"), "wrist.flexion": ("Bend", "back", "to the palm"),
    "radial_deviation": ("Sideways", "little finger", "thumb"), "upleg.flexion": ("Swing", "back", "forward"), "upleg.abduction": ("Out sideways", "in", "out"),
    "dorsiflexion": ("Tip the foot", "down", "up"), "inversion": ("Roll the sole", "out", "in"), "ball.flexion": ("Curl", "up", "down"), "spread": ("Spread", "together", "apart"),
    "thumb1.abduction": ("Away from the palm", "in", "out"), "thumb1.flexion": ("Across the palm", "out", "across"), "opposition": ("Roll", "nail to the back", "nail to the front"), "flexion": ("Bend", "back", "forward"), "abduction": ("Out sideways", "in", "out"),
}  # fmt: skip
GROUPS = ("Body", "Head", "Left arm", "Left hand", "Right arm", "Right hand", "Left leg", "Right leg", "Left front leg", "Right front leg", "Left middle leg", "Right middle leg", "Left back leg", "Right back leg", "Tail", "Wings", "Other")
HIDDEN = re.compile(r"twist|_proc|_null|teeth|tongue|_world|_end\b")  # joints that only carry skin: nobody poses these by hand


def bare(joint: str) -> tuple[str, str]:
    """("l", "r" or "", the rest of the name)."""
    m = re.match(r"^([lr])_(.+)$", joint)
    if m:
        return m[1], m[2]
    m = re.match(r"^(.+)\.([LR])$", joint)
    return (m[2].lower(), m[1]) if m else ("", joint)


def label(joint: str) -> str:
    """What to call a joint."""
    if joint in JOINTS:
        return JOINTS[joint]
    side, name = bare(joint)
    said = JOINTS.get(name) or re.sub(r"[_\W]+", " ", re.sub(r"^c_", "", name)).strip()
    said = re.sub(r"(?<=[a-z])(?=\d)", " ", said)
    return f"{SIDES[side]} {said}" if side else said[:1].upper() + said[1:]


def turn_words(joint: str, dof: str) -> tuple[str, str, str]:
    """(what a degree of freedom does, its low end, its high end)."""
    _side, name = bare(joint)
    got = TURNS.get(f"{name}.{dof}") or TURNS.get(dof)
    return got or (dof.replace("_", " ").capitalize(), "less", "more")


def group(joint: str) -> str:
    side, name = bare(joint)
    at = SIDES.get(side, "")
    if name.startswith((*FINGERS, "thumb")):
        return f"{at} hand" if at else "Other"
    if "wing" in name:
        return "Wings"
    legs = re.search(r"(?:^(scapula|shoulder|elbow|carpus|forepaw)|_front$|^front)|(_mid$|^mid)|(^(?:hip|stifle|hock|hindpaw)(?:_end)?$|_hind$|^rear|^hind|^back(?=[A-Z_]))", name)
    if at and legs:
        return f"{at} {'middle' if legs[2] else 'back' if legs[3] else 'front'} leg"
    if re.match(r"clavicle|uparm|upperarm|lowarm|lowerarm|wrist|humerus|scapula|shoulder|elbow|carpus|hand|fore", name):
        return f"{at} arm" if at else "Other"
    if re.match(r"upleg|lowleg|thigh|shin|talocrural|subtalar|ball|foot|hip|knee|stifle|hock|ankle|coxa|femur|tibia|tarsus|hind|toe|paw|hoof", name):
        return f"{at} leg" if at else "Other"
    if "tail" in name:
        return "Tail"
    if re.search(r"neck|head|jaw|eye|ear", name):
        return "Head"
    if re.search(r"root|spine|pelvis|chest|hips|back|thorax|waist|torso|body", name):
        return "Body"
    return "Other"


@dataclass(frozen=True)
class Control:
    joint: str  # the point that is dragged
    turns: str  # the joint whose angles it stands for
    label: str
    group: str
    shape: str  # "body" (a wide ring), "ring", "box" (the end of a limb), "dot" (small: fingers, toes, collarbones)
    size: float  # metres across


def controls(lim) -> list[Control]:
    """The controls of a body, in its joints' order."""
    sk, has = lim.sk, {int(j) for j in lim._dof_joint}
    _, t = lim.world(np.zeros((1, lim.D)))
    t = t[0]
    tall = max(float(np.ptp(t[:, 2])), 1e-3)
    out = []
    for j, name in enumerate(sk.joints):
        up = int(lim.parents[j])
        if HIDDEN.search(name):
            continue
        below = [c for c in has if _under(lim, c, j)]
        if j not in has:  # a limb end that does not turn itself: dragged, it turns the joint above
            if up not in has or below or any(int(lim.parents[c]) == up and c in has for c in range(lim.J)) or group(name).endswith("hand"):
                continue
        side, short = bare(name)
        g = group(name)
        if short in ("subtalar",):  # its angle is on the foot's card
            continue
        if name in ("root", "c_spine3", "c_head", "head", "chest") or (g == "Body" and not side and up < 0):
            shape, size = "body", {"root": 0.21, "c_spine3": 0.2, "chest": 0.2, "c_head": 0.15, "head": 0.15}.get(name, 0.15)
        elif g.endswith("hand") or short in ("clavicle", "ball") or g == "Tail" or name in ("c_jaw", "jaw"):
            shape, size = "dot", 0.018 if g.endswith("hand") else 0.03
        elif short in ("wrist", "talocrural", "hand", "foot", "forepaw", "hindpaw") or not below:
            shape, size = "box", 0.075
        else:
            shape, size = "ring", 0.06 if g == "Body" or name == "c_neck" else 0.08
        out.append(Control(name, name if j in has else sk.joints[up], label(name), g, shape, size * tall / 1.75))
    return out


def _under(lim, c: int, j: int) -> bool:
    c = int(lim.parents[c])
    while c >= 0:
        if c == j:
            return True
        c = int(lim.parents[c])
    return False


def dofs_at(lim, joint: str) -> list[tuple[int, str]]:
    """[(its place in ``q``, degree of freedom)] of a joint."""
    return [(k, d) for k, (j, d) in enumerate(lim.dofs) if j == joint]


def on_card(lim, joint: str) -> list[tuple[int, str, str]]:
    """[(place in ``q``, joint, degree of freedom)] a joint's card shows: a foot's sideways roll is a joint of its own."""
    out = [(k, joint, d) for k, d in dofs_at(lim, joint)]
    side, name = bare(joint)
    if name == "talocrural":
        out += [(k, f"{side}_subtalar", d) for k, d in dofs_at(lim, f"{side}_subtalar")]
    return out


def axes(lim, q, ks) -> np.ndarray:
    """(n, 3): the axis in the skeleton's space each degree of freedom ``ks`` turns about, in the pose ``q``."""
    q = np.asarray(q, float)
    Q = np.repeat(q[None], 2 * len(ks), 0)
    h = 1.0
    for i, k in enumerate(ks):
        Q[2 * i, k] += h
        Q[2 * i + 1, k] -= h
    js = [int(lim._dof_joint[k]) for k in ks]
    R = lim.world(Q)[0]
    out = np.zeros((len(ks), 3))
    for i, j in enumerate(js):
        D = R[2 * i, j] @ R[2 * i + 1, j].T
        w = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]])
        out[i] = w / max(np.linalg.norm(w), 1e-12)
    return out


def turn_free(lim, q, joint: str, R: np.ndarray) -> np.ndarray:
    """``q`` with ``joint`` turned by the rotation ``R`` (skeleton space), as near to that as its own degrees of freedom allow."""
    from .core.rig import control

    q = np.array(q, float)
    ks = np.array([k for k, _d in dofs_at(lim, joint)])
    if not len(ks):
        return q
    if len(ks) < 3:  # what is left of the turn about each axis it has
        w = _vector(R)
        A = axes(lim, q, ks)
        q[ks] += np.degrees(np.linalg.lstsq(A.T, w, rcond=None)[0])
        return q
    j = lim.sk.index(joint)
    zero = q.copy()
    zero[ks] = 0.0
    P = lim.world(zero[None])[0][0, j]  # the joint with its own angles at rest
    now = lim.world(q[None])[0][0, j]
    q[ks] = control.ball_angles(lim, ks, (P.T @ R @ now)[None], near=q[ks][None])[0]
    return q


def _vector(R: np.ndarray) -> np.ndarray:
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = np.linalg.norm(w)
    return np.zeros(3) if n < 1e-12 else w / n * float(np.arccos(c))


def about(axis, deg: float) -> np.ndarray:
    a = np.asarray(axis, float) / max(np.linalg.norm(axis), 1e-12)
    t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)


# -- typed angles in any order (Blender's rotation modes) ----------------------------------------------------------
ORDERS = ("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX")


def to_order(R: np.ndarray, order: str = "XYZ") -> np.ndarray:
    """The three angles (degrees, about X, Y and Z) that turn by ``R`` when applied in ``order``, first letter first."""
    i, j, k = ("XYZ".index(x) for x in order)
    s = 1.0 if (j - i) % 3 == 1 else -1.0
    y = np.arcsin(np.clip(-s * R[k, i], -1, 1))
    if abs(R[k, i]) < 1 - 1e-9:
        x, z = np.arctan2(s * R[k, j], R[k, k]), np.arctan2(s * R[j, i], R[i, i])
    else:
        x, z = np.arctan2(-s * R[j, k], R[j, j]), 0.0
    out = np.zeros(3)
    out[[i, j, k]] = np.degrees([x, y, z])
    return out


def from_order(angles, order: str = "XYZ") -> np.ndarray:
    R = np.eye(3)
    for x in order:
        i = "XYZ".index(x)
        R = about(np.eye(3)[i], float(angles[i])) @ R
    return R


def _own_turn(lim, q, joint: str) -> np.ndarray:
    """How a joint is turned from its rest, about the body's own axes as they are at its rest."""
    ks = [k for k, _d in dofs_at(lim, joint)]
    j = lim.sk.index(joint)
    zero = np.array(q, float)
    zero[ks] = 0.0
    R = lim.world(np.stack([zero, np.asarray(q, float), np.zeros(lim.D)]))[0][:, j]
    return R[2] @ R[0].T @ R[1] @ R[2].T


def read_xyz(lim, q, joint: str, order: str = "XYZ") -> np.ndarray:
    """A joint's turn from rest as three angles about the body's X (its left), Y (its back) and Z (up), as Blender shows them."""
    return to_order(_own_turn(lim, q, joint), order)


def set_xyz(lim, q, joint: str, angles, order: str = "XYZ") -> np.ndarray:
    """``q`` with a joint that turns every way turned from rest by those three angles."""
    from .core.rig import control

    q = np.array(q, float)
    ks = np.array([k for k, _d in dofs_at(lim, joint)])
    R0 = lim.world(np.zeros((1, lim.D)))[0][0, lim.sk.index(joint)]
    q[ks] = control.ball_angles(lim, ks, (R0.T @ from_order(angles, order) @ R0)[None], near=q[ks][None])[0]
    return q


# -- hands ---------------------------------------------------------------------------------------------------------
OPEN = -8.0  # a flat hand's knuckles
SHAPES = {  # per finger curl (thumb, index, middle, ring, little), then spread
    "Relaxed": ((0.12, 0.18, 0.24, 0.3, 0.34), 0.1), "Flat": ((0.0, 0.0, 0.0, 0.0, 0.0), 0.0), "Spread": ((0.0, 0.0, 0.0, 0.0, 0.0), 1.0),
    "Fist": ((1.0, 1.0, 1.0, 1.0, 1.0), 0.0), "Point": ((0.85, 0.0, 1.0, 1.0, 1.0), 0.0), "Grip": ((0.6, 0.62, 0.66, 0.7, 0.74), 0.0),
    "Pinch": ((0.45, 0.5, 0.35, 0.3, 0.28), 0.1), "Thumb up": ((0.0, 1.0, 1.0, 1.0, 1.0), 0.0), "Two": ((0.9, 0.0, 0.0, 1.0, 1.0), 0.6),
}  # fmt: skip
HAND = ("thumb", *FINGERS)
FAN = {"index": 1.0, "ring": 0.65, "pinky": 1.0}  # how much of its own reach each finger uses in a full spread: the middle one stays


def has_hand(lim, side: str) -> bool:
    return (f"{side}_index1", "flexion") in lim._index


def _finger(lim, side: str, f: str) -> tuple[list[int], np.ndarray, np.ndarray]:
    """(places in ``q``, open angles, angles in this body's own tight fist) of a finger or the thumb, its spread left out."""
    from .fist import closed

    shut = closed(lim, side)
    ks = [k for k, (j, d) in enumerate(lim.dofs) if j.startswith(f"{side}_{f}") and d != "spread"]
    names = [lim.dofs[k] for k in ks]
    flat = np.array([OPEN if f != "thumb" and j.endswith("1") else 0.0 for j, _d in names])
    return ks, flat, np.array([shut[n] for n in names])


def _fan(lim, side: str) -> list[tuple[int, str, float, float]]:
    """[(place in ``q``, finger, degrees apart in a full spread, degrees in a tight fist)]."""
    from .fist import closed

    shut, out = closed(lim, side), []
    for f in FINGERS:
        k = lim._index.get((f"{side}_{f}1", "spread"))
        if k is not None:
            out.append((k, f, FAN.get(f, 0.0) * float(lim.box_hi[k]), shut[f"{side}_{f}1", "spread"]))
    return out


def read_hand(lim, q, side: str) -> dict:
    """{"curl": {finger: 0..1}, "spread": 0..1} of a hand as it is."""
    q = np.asarray(q, float)
    curl = {}
    for f in HAND:
        ks, flat, shut = _finger(lim, side, f)
        way = shut - flat
        curl[f] = float((q[ks] - flat) @ way / max(way @ way, 1e-9))
    spread = [(q[k] - shut * np.clip(curl[f], 0, 1)) / (wide - shut * np.clip(curl[f], 0, 1)) for k, f, wide, shut in _fan(lim, side) if wide]
    return {"curl": curl, "spread": float(np.mean(spread)) if spread else 0.0}


def set_hand(lim, q, side: str, curl=None, spread: float | None = None) -> np.ndarray:
    """``q`` with a hand's fingers curled (0 flat to 1 this body's tight fist; one number, or {finger: number}) and spread (0 to 1)."""
    q = np.array(q, float)
    was = read_hand(lim, q, side)
    now = dict(was["curl"])
    if curl is not None:
        now.update(curl if isinstance(curl, dict) else dict.fromkeys(HAND, curl))
        for f in curl if isinstance(curl, dict) else HAND:
            ks, flat, shut = _finger(lim, side, f)
            q[ks] = flat + now[f] * (shut - flat)
    apart = was["spread"] if spread is None else spread
    for k, f, wide, shut in _fan(lim, side):  # closing, the fingers draw together
        near = shut * np.clip(now[f], 0, 1)
        q[k] = near + apart * (wide - near) if wide else near
    i = lim._index.get((f"{side}_thumb1", "flexion"))
    if i is not None and curl is None and spread is not None:
        q[i] = min(q[i], 0.8 * spread * float(lim.box_lo[i]))  # the thumb goes out to its side
    return q


def hand_shape(lim, q, side: str, shape: str) -> np.ndarray:
    fingers, spread = SHAPES[shape]
    q = set_hand(lim, q, side, spread=0.0)
    return set_hand(lim, q, side, dict(zip(HAND, fingers, strict=True)), spread)


# -- feet ----------------------------------------------------------------------------------------------------------
ROLL = (-35.0, 70.0)  # degrees a foot rolls back on its heel and up on its toes


def has_foot(lim, side: str) -> bool:
    return all((f"{side}_{j}", d) in lim._index for j, d in (("lowleg", "flexion"), ("talocrural", "dorsiflexion"), ("ball", "flexion")))


def read_roll(lim, q, side: str) -> float:
    """How far the heel is up (above 0) or the toes are (below 0), in degrees from the foot's own rest."""
    ids = [lim.sk.index(f"{side}_{j}") for j in ("talocrural", "ball")]
    t = lim.world(np.stack([np.zeros(lim.D), np.asarray(q, float)]))[1][:, ids]
    d = t[:, 1] - t[:, 0]
    pitch = np.degrees(np.arctan2(-d[:, 2], np.linalg.norm(d[:, :2], axis=1)))
    return float(pitch[1] - pitch[0])


def set_roll(lim, q, side: str, deg: float) -> np.ndarray:
    """``q`` with a foot rolled from heel to toe: below 0 the toes come up round the heel, above 0 the heel comes up round the
    ball of the foot while the toes stay flat. The hips stay; knee and hip give way."""
    from .core.rig import control

    q = np.array(q, float)
    by = float(np.clip(deg, *ROLL)) - read_roll(lim, q, side)
    if abs(by) < 1e-6:
        return q
    ankle_, ball_ = (f"{side}_{j}" for j in ("talocrural", "ball"))
    ids = [lim.sk.index(ankle_), lim.sk.index(ball_)]
    toe = lim._index[ball_, "flexion"]
    now = read_roll(lim, q, side)
    want, way = now + by, _toe_way(lim, side)
    # past flat the pivot changes from heel to ball, so a roll through flat goes there first
    for step in ([0.0] if now * want < 0 and abs(now) > 0.5 else []) + [want]:
        was = read_roll(lim, q, side)
        t = lim.world(q[None])[1][0, ids]
        ankle, ball = t
        ahead = (ball - ankle) * [1, 1, 0]
        ahead = ahead / max(np.linalg.norm(ahead), 1e-9)
        axis = np.cross([0.0, 0.0, 1.0], ahead)  # to the foot's own left: a turn about it tips the toes down
        heel = ankle - 0.35 * np.linalg.norm(ball - ankle) * ahead
        heel[2] = ball[2]
        rises = max(step, was) > 0.5
        pivot = ball if rises else heel
        R = about(axis, step - was)
        to = np.stack([pivot + R @ (ankle - pivot), pivot + R @ (ball - pivot)])
        # what carries the weight stays put; the other end goes as far as the ankle lets it
        goals = [control.Goal(ankle_, (0, 0, 0), weight=0.05 if rises else 1.0, chain=2), control.Goal(ball_, (0, 0, 0), weight=1.0 if rises else 0.05, chain=3)]
        q = control.solve_frames(lim, goals, to[None], q[None], iters=60)[0][0]
        if rises:
            q[toe] -= way * (read_roll(lim, q, side) - was)
    return q


def _toe_way(lim, side: str) -> float:
    """1 when a rising toe angle turns the toes down with the foot, -1 when it turns them up."""
    memo = lim.__dict__.setdefault("_toe_way", {})
    if side not in memo:
        i = lim._index[f"{side}_ball", "flexion"]
        t = lim.world(np.zeros((1, lim.D)))[1][0]
        ankle, ball = (t[lim.sk.index(f"{side}_{j}")] for j in ("talocrural", "ball"))
        ahead = (ball - ankle) * [1, 1, 0]
        memo[side] = float(np.sign(axes(lim, np.zeros(lim.D), [i])[0] @ np.cross([0.0, 0.0, 1.0], ahead))) or 1.0
    return memo[side]
