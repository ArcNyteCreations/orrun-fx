# SPDX-License-Identifier: GPL-3.0-or-later
"""The face of an imported body: the blend shapes of its FBX become the 52 shapes our face commands move.

Names are matched for Character Creator's four facial profiles and for files that use the ARKit names. Character
Creator opens the jaw and turns the eyes with bones and lets its shapes only correct the skin, so the jaw bone's part is
added here, and the eyeballs are the points that follow the eye bones. The result is the ``face.npz`` that
``character/face.py`` reads, the same as for people we make ourselves. Plan: docs/plans/import-face.md.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..interchange.model import Doc, Mesh, Skin
from ..interchange.props import body_joints, body_parts, through
from . import face

JAW_OPEN = 30.0  # degrees Character Creator's jaw bone turns at a full Jaw_Open
JAW_OPEN_OLD = 35.0  # and at its Traditional profile's A25_Jaw_Open
JAW_SLIDE = {"jawForward": (0.0, -0.0075, 0.0), "jawLeft": (0.0066, 0.0, 0.0), "jawRight": (-0.0066, 0.0, 0.0)}  # metres
HOLDS = 0.5  # a mesh whose own shape moves its jaw this much of the bone's way already holds the bone's part
STILL = 1e-6  # metres: what moves less does not move
LID_REACH = 1.45  # eyeball radii from its centre within which a point that a blink moves is a lid
EYE = 0.0125  # metres: an eyeball's radius on that figure
TALL = 1.7  # metres: the figure JAW_SLIDE is for


def _both(*names: str) -> tuple[str, ...]:
    return tuple(n + s for n in names for s in "LR")


# What may stand for each shape, best first: a name, or several whose moves add up. The ARKit name itself is always tried
# first, which also covers Character Creator's Traditional profile (A14_Eye_Blink_Left). L and R at the end of a key
# here fill in for Left and Right.
_SIDED = {
    "browDown": ["Brow_Drop", "Brow_Down"],
    "browOuterUp": ["Brow_Raise_Outer"],
    "eyeBlink": ["Eye_Blink"],
    "eyeSquint": ["Eye_Squint", "Eye_Squint_Inner"],
    "eyeWide": ["Eye_Wide", "Eye_Widen"],
    "eyeLookUp": ["Eye_{s}_Look_Up", "Eye_Look_Up_{s}"],
    "eyeLookDown": ["Eye_{s}_Look_Down", "Eye_Look_Down_{s}"],
    "eyeLookIn": ["Eye_{s}_Look_{o}", "Eye_Look_{O}_{s}"],
    "eyeLookOut": ["Eye_{s}_Look_{s}", "Eye_Look_{S}_{s}"],
    "cheekSquint": ["Cheek_Raise", "Eye_Cheek_Raise"],
    "noseSneer": ["Nose_Sneer", "Nose_Wrinkle_Upper"],
    "jaw": ["Jaw"],
    "mouth": ["Mouth"],
    "mouthSmile": ["Mouth_Smile", "Mouth_Corner_Pull"],
    "mouthFrown": ["Mouth_Frown", "Mouth_Corner_Depress"],
    "mouthDimple": ["Mouth_Dimple"],
    "mouthUpperUp": ["Mouth_Up_Upper", "Mouth_UpperLip_Raise"],
    "mouthLowerDown": ["Mouth_Down_Lower", "Mouth_LowerLip_Depress"],
    "mouthPress": ["Mouth_Press", "Mouth_Lips_Press"],
    "mouthStretch": ["Mouth_Stretch"],
}
_WHOLE: dict[str, list[tuple[str, ...]]] = {
    "browInnerUp": [_both("Brow_Raise_Inner_"), _both("Brow_Raise_In_")],
    "cheekPuff": [_both("Cheek_Puff_"), _both("Mouth_Cheek_Blow_")],
    "jawOpen": [("Jaw_Open",)],
    "jawForward": [("Jaw_Forward",), ("Jaw_Fwd",)],
    "mouthFunnel": [("Mouth_Funnel",), _both("Mouth_Funnel_Up_", "Mouth_Funnel_Down_"), _both("Mouth_Funnel_U", "Mouth_Funnel_D")],
    "mouthPucker": [("Mouth_Pucker",), _both("Mouth_Pucker_Up_", "Mouth_Pucker_Down_"),
                    _both("Mouth_Lips_Purse_U", "Mouth_Lips_Purse_D")],
    "mouthRollUpper": [("Mouth_Roll_In_Upper",), _both("Mouth_Roll_In_Upper_"), _both("Mouth_UpperLip_Bite_")],
    "mouthRollLower": [("Mouth_Roll_In_Lower",), _both("Mouth_Roll_In_Lower_"), _both("Mouth_LowerLip_Bite_")],
    "mouthShrugUpper": [("Mouth_Shrug_Upper",), _both("Mouth_Mouth_Press_U")],
    "mouthShrugLower": [("Mouth_Shrug_Lower",), _both("Mouth_Mouth_Press_D")],
    "mouthClose": [("Mouth_Close",), _both("Mouth_Lips_Together_U", "Mouth_Lips_Together_D")],
    "tongueOut": [("Tongue_Out",), ("V_Tongue_Out",)],
}  # fmt: skip


def _table() -> dict[str, list[tuple[str, ...]]]:
    out: dict[str, list[tuple[str, ...]]] = {}
    for name, others in _SIDED.items():
        for word, far in (("Left", "Right"), ("Right", "Left")):
            s = word[0]
            said = [o.format(s=s, o=far[0], S=word, O=far) if "{" in o else f"{o}_{s}" for o in others]
            out[name + word] = [(n,) for n in (name + word, name + s, *said, *(n[:-1] + word for n in said if n.endswith("_" + s)))]
    for n, ways in _WHOLE.items():
        out[n] = [(n,), *ways]
    return out


SHAPES = _table()  # our name -> the ways a file may say it


def plain(name: str) -> str:
    """A shape's name without what programs add or spell their own way: ``Body.A14_Eye_Blink_Left`` is eyeblinkleft."""
    s = re.sub(r"^[A-Z]\d\d_", "", re.split(r"[.:|]", name)[-1])
    return re.sub(r"[^a-z0-9]", "", s.lower())


def match(names) -> dict[str, tuple[str, ...]]:
    """{our shape: the file's own names whose moves add up to it}, for those the file has."""
    has: dict[str, str] = {}
    for n in names:
        has.setdefault(plain(n), n)
    out = {}
    for ours, ways in SHAPES.items():
        for way in ways:
            if all(plain(w) in has for w in way):
                out[ours] = tuple(has[plain(w)] for w in way)
                break
    return out


def _below(parents: np.ndarray, tops: set[int]) -> set[int]:
    """Joints ``tops`` and every joint under them (parents come before children)."""
    out = set(tops)
    for j, p in enumerate(parents):
        if int(p) in out:
            out.add(j)
    return out


def _jaw_joint(names: list[str], parents: np.ndarray) -> int:
    """The bone that opens the jaw: the nearest to the root that is named for it, or -1."""
    hits = {j for j, n in enumerate(names) if re.search(r"jaw", n, re.I) and not re.search(r"end|nub|upper", n, re.I)}
    return min((j for j in hits if int(parents[j]) not in hits), default=-1)


def _eye_joints(names: list[str]) -> set[int]:
    """Bones that turn an eyeball: CC_Base_L_Eye, LeftEye, eye.R, FACIAL_L_Eye."""
    ball = re.compile(r"(^|[^a-z])((l|r|left|right)[ _.]?eye(ball)?|eye(ball)?[ _.]?(l|r|left|right))$", re.I)
    return {j for j, n in enumerate(names) if ball.search(re.split(r"[:|]", n)[-1])}


def _similarity(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    """(M, largest error) with ``b = a @ M[:, :3].T + M[:, 3]``."""
    m = np.linalg.lstsq(np.column_stack([a, np.ones(len(a))]), b, rcond=None)[0].T
    return m, float(np.abs(a @ m[:, :3].T + m[:, 3] - b).max())


def _ball(p: np.ndarray) -> tuple[np.ndarray, float]:
    """Centre and radius of the sphere nearest to the points."""
    c0 = p.mean(0)
    q = p - c0
    x = np.linalg.lstsq(np.column_stack([2 * q, np.ones(len(q))]), (q * q).sum(1), rcond=None)[0]
    return x[:3] + c0, float(np.sqrt(max(x[3] + x[:3] @ x[:3], 0.0)))


def bring(scene: Doc, package: str | Path) -> dict:
    """Write the face of the body in ``scene`` (from ``props.body_scene``) beside ``package``, which was made from the same
    scene. Returns a report: how many of the 52 shapes the file has, and which it lacks. Nothing is written without any."""
    from ..scene.usd_character import read_body

    parts = body_parts(scene)
    names = sorted({n for _, x, _ in parts for n in x.shapes})
    found = match(names)
    if not found:
        why = "none of its blend shapes is a face shape we know" if names else "the file has no blend shapes"
        return {"shapes": 0, "notes": [f"{why}: the face can't blink, look or talk"]}
    rest = read_body(package).frames[0]
    start = np.cumsum([0] + [len(x.points) for _, x, _ in parts])
    if start[-1] != len(rest):
        raise ValueError(f"the body has {len(rest)} points and the file {start[-1]}")
    posed = np.concatenate([through(m, x.points) for _, x, m in parts])
    turn, off = _similarity(posed, rest)  # the file's axes and size to ours
    if off > 1e-4:
        raise ValueError(f"the body's points are not in the file's order ({1000 * off:.1f} mm off)")
    moves = np.zeros((len(SHAPES), len(rest), 3), np.float32)
    order = list(SHAPES)
    jaw = _jaw(scene, parts, turn)
    held = []
    old = any(re.match(r"A25_", n) for n in names)
    slide = float(np.ptp(rest[:, 2])) / TALL
    for ours, theirs in found.items():
        i = order.index(ours)
        for k, (_, x, m) in enumerate(parts):
            here = moves[i, start[k]:start[k + 1]]
            for t in theirs:
                if t in x.shapes:
                    at, by = x.shapes[t]
                    d = np.einsum("nab,nb->na", m[at, :3, :3], by) if m.ndim == 3 else by @ m[:3, :3].T
                    np.add.at(here, at, (d @ turn[:, :3].T).astype(np.float32))
            if jaw is None:
                continue
            place, w = jaw[0], jaw[1][k]
            if ours == "jawOpen":
                a = np.radians(JAW_OPEN_OLD if old else JAW_OPEN)
                q = rest[start[k]:start[k + 1]] - place
                # about the line through the jaw's joint from ear to ear, chin down and back
                c, s = np.cos(a), np.sin(a)
                bone = np.column_stack([np.zeros(len(q)), (c - 1) * q[:, 1] - s * q[:, 2], s * q[:, 1] + (c - 1) * q[:, 2]])
            elif ours in JAW_SLIDE:
                bone = np.broadcast_to(np.array(JAW_SLIDE[ours]) * slide, here.shape)
            else:
                continue
            bone = bone * w[:, None]
            size = float((bone * bone).sum())
            if size and float((here * bone).sum()) < HOLDS * size:
                here += bone.astype(np.float32)
                held.append(k)
    eyes, notes = _eyes(scene, parts, start, rest, moves, order)
    ids = np.flatnonzero(np.abs(moves).max((0, 2)) > STILL)
    face.save(package, order, SimpleNamespace(face_ids=ids, face=moves[:, ids], points=rest, eyes=[e[:3] for e in eyes],
                                              lids=[e[3] for e in eyes]))  # fmt: skip
    lacks = [n for n in order if n not in found]
    if lacks:
        notes.append("the file has no shape for " + ", ".join(lacks))
    if jaw is None and "jawOpen" in found:
        notes.append("the file has no jaw bone: teeth and tongue move only where their own shapes do")
    eyes_turn = sum(len(e[0]) > 0 for e in eyes)
    can = [w for w, ok in (("blink", "eyeBlinkLeft" in found and "eyeBlinkRight" in found), ("look", eyes_turn == 2),
                           ("talk", "jawOpen" in found and any(n.startswith("mouth") for n in found))) if ok]  # fmt: skip
    return {"shapes": len(found), "can": can, "jaw_bone": bool(held), "eyes": eyes_turn, "notes": notes}


def _joints(scene: Doc, x: Mesh) -> tuple[list[str], np.ndarray]:
    """(names, parents) of the bones a part follows."""
    sk = scene.nodes[_skin(x).skeleton].skeleton()
    return sk.names, sk.parents


def _skin(x: Mesh) -> Skin:
    assert x.skin is not None
    return x.skin


def _follows(x: Mesh, joints: set[int]) -> np.ndarray:
    """How much each point of a part follows these bones, 0 to 1."""
    k = _skin(x)
    return np.where(np.isin(k.joints, list(joints)), k.weights, 0.0).sum(1)


def _jaw(scene: Doc, parts, turn: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]] | None:
    """(the jaw joint in the body's space, how much each part's points follow it), or None without such a bone."""
    place, follow = None, []
    for _, x, _m in parts:
        w = np.zeros(len(x.points))
        if x.skin is not None:
            names, parents = _joints(scene, x)
            j = _jaw_joint(names, parents)
            if j >= 0:
                w = _follows(x, _below(parents, {j}))
                place = body_joints(scene, x)[j] @ turn[:, :3].T + turn[:, 3]
        follow.append(w)
    return None if place is None or not any(w.any() for w in follow) else (place, follow)


def _eyes(scene: Doc, parts, start: np.ndarray, rest: np.ndarray, moves: np.ndarray, order: list[str]):
    """([left, right] as (points, centre, radius, lid points), notes). An eyeball is what follows an eye bone."""
    ids = [start[k] + np.flatnonzero(_follows(x, _eye_joints(_joints(scene, x)[0])) > 0.5)
           for k, (_, x, _m) in enumerate(parts) if x.skin is not None]  # fmt: skip
    ball = np.concatenate([np.zeros(0, np.int64), *ids])
    out, notes = [], []
    middle = rest[ball, 0].mean() if len(ball) else 0.0
    for side, sign in (("Left", 1.0), ("Right", -1.0)):  # the character faces -Y, so its left is +X
        mine = ball[sign * (rest[ball, 0] - middle) > 0]
        centre, radius = _ball(rest[mine]) if len(mine) >= 8 else (np.zeros(3), 0.0)
        if not 0.5 * EYE < radius / (np.ptp(rest[:, 2]) / TALL) < 2.0 * EYE:
            out.append((np.zeros(0, np.int64), centre, 0.0, np.zeros(0, np.int64)))
            notes.append(f"no {side.lower()} eyeball was found, so it can't turn")
            continue
        blink = np.linalg.norm(moves[order.index("eyeBlink" + side)], axis=1) > 1e-5
        blink[ball] = False
        lids = np.flatnonzero(blink & (np.linalg.norm(rest - centre, axis=1) < LID_REACH * radius))
        out.append((mine, centre, radius, lids))
    return out, notes


__all__ = ["SHAPES", "bring", "match", "plain"]
