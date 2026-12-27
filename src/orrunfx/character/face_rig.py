# SPDX-License-Identifier: GPL-3.0-or-later
"""The face as an animator moves it (docs/POSING.md, "The head window"): dots on the brows, lids, eyes, nose, cheeks, lips and jaw,
each moving the face shapes under it, and ready shapes of the mouth for talking.

A dot goes from -1 to 1 across (towards the person's left) and up. ``put`` turns that into face shapes, ``read`` finds where a dot
stands on a face somebody else moved: an expression, a voice line, a capture."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SIDES = ("Left", "Right")


@dataclass(frozen=True)
class Dot:
    """One control. Each way holds the shapes it turns on; a way with none doesn't move."""

    name: str  # what the app calls it
    group: str
    side: str  # "Left", "Right" or "" down the middle
    left: tuple[str, ...] = ()  # towards the person's left
    right: tuple[str, ...] = ()
    up: tuple[str, ...] = ()
    down: tuple[str, ...] = ()

    @property
    def shapes(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self.left, *self.right, *self.up, *self.down)))


def _dots() -> dict[str, Dot]:
    out = {}
    for s in SIDES:
        out_, in_ = ("left", "right") if s == "Left" else ("right", "left")  # away from the nose, and towards it
        k = s[0].lower()
        out[f"brow_{k}"] = Dot(f"{s} brow", "Brows", s, up=(f"browOuterUp{s}",), down=(f"browDown{s}",))
        out[f"lid_{k}"] = Dot(f"{s} upper lid", "Eyes", s, up=(f"eyeWide{s}",), down=(f"eyeBlink{s}",))
        out[f"low_lid_{k}"] = Dot(f"{s} lower lid", "Eyes", s, up=(f"eyeSquint{s}",))
        out[f"eye_{k}"] = Dot(f"{s} eye", "Eyes", s, up=(f"eyeLookUp{s}",), down=(f"eyeLookDown{s}",),
                              **{out_: (f"eyeLookOut{s}",), in_: (f"eyeLookIn{s}",)})  # fmt: skip
        out[f"nose_{k}"] = Dot(f"{s} nostril", "Nose and cheeks", s, up=(f"noseSneer{s}",))
        out[f"cheek_{k}"] = Dot(f"{s} cheek", "Nose and cheeks", s, up=(f"cheekSquint{s}",), **{out_: ("cheekPuff",)})
        out[f"corner_{k}"] = Dot(f"{s} mouth corner", "Mouth", s, up=(f"mouthSmile{s}",), down=(f"mouthFrown{s}",),
                                 **{out_: (f"mouthStretch{s}",), in_: (f"mouthPress{s}",)})  # fmt: skip
    out["brows"] = Dot("Middle of the brows", "Brows", "", up=("browInnerUp",))
    out["upper_lip"] = Dot("Upper lip", "Mouth", "", up=("mouthUpperUpLeft", "mouthUpperUpRight"), down=("mouthRollUpper",))
    out["lower_lip"] = Dot("Lower lip", "Mouth", "", up=("mouthRollLower",), down=("mouthLowerDownLeft", "mouthLowerDownRight"))
    out["mouth"] = Dot("Whole mouth", "Mouth", "", left=("mouthLeft",), right=("mouthRight",), up=("mouthPucker",), down=("mouthFunnel",))
    out["jaw"] = Dot("Jaw", "Jaw", "", left=("jawLeft",), right=("jawRight",), down=("jawOpen",))
    return out


DOTS = _dots()
WAYS = {"left": (0, 1.0), "right": (0, -1.0), "up": (1, 1.0), "down": (1, -1.0)}

# The sliders beside the picture, in this order: every shape a face has, once. A name without its side stands for left and right.
SLIDERS = {
    "Brows": {"browInnerUp": "Middle up", "browOuterUp": "Up", "browDown": "Down"},
    "Eyes": {"eyeBlink": "Shut", "eyeWide": "Wide", "eyeSquint": "Squint", "eyeLookUp": "Look up", "eyeLookDown": "Look down",
             "eyeLookIn": "Look in", "eyeLookOut": "Look out"},
    "Nose and cheeks": {"noseSneer": "Sneer", "cheekSquint": "Cheek up", "cheekPuff": "Puff"},
    "Jaw": {"jawOpen": "Open", "jawForward": "Forward", "jawLeft": "To their left", "jawRight": "To their right"},
    "Mouth": {"mouthSmile": "Smile", "mouthFrown": "Frown", "mouthFunnel": "O", "mouthPucker": "Pucker", "mouthClose": "Lips together",
              "mouthUpperUp": "Upper lip up", "mouthLowerDown": "Lower lip down", "mouthStretch": "Stretch", "mouthPress": "Press",
              "mouthDimple": "Dimple", "mouthRollUpper": "Upper lip in", "mouthRollLower": "Lower lip in", "mouthShrugUpper": "Upper lip push",
              "mouthShrugLower": "Lower lip push", "mouthLeft": "To their left", "mouthRight": "To their right", "tongueOut": "Tongue out"},
}  # fmt: skip
ALONE = frozenset(("browInnerUp", "cheekPuff", "jawOpen", "jawForward", "jawLeft", "jawRight", "mouthFunnel", "mouthPucker", "mouthClose", "mouthRollUpper",
                   "mouthRollLower", "mouthShrugUpper", "mouthShrugLower", "mouthLeft", "mouthRight", "tongueOut"))  # fmt: skip


def paired(shape: str) -> bool:
    """Whether a slider's shape stands for one on the left and one on the right."""
    return shape not in ALONE


def _both(**shapes: float) -> dict[str, float]:
    return {f"{n}{s}": v for n, v in shapes.items() for s in SIDES}


# What the mouth does for the sounds of speech: the name on the button, then the shapes. Lips together needs the jaw's opening to work
# against (Face.moves), so M opens the jaw a little under shut lips, as people do.
MOUTHS: dict[str, dict[str, float]] = {
    "rest": {},
    "ah": {"jawOpen": 0.55, **_both(mouthLowerDown=0.2, mouthUpperUp=0.12)},
    "eh": {"jawOpen": 0.32, **_both(mouthStretch=0.22, mouthLowerDown=0.25, mouthUpperUp=0.18)},
    "ee": {"jawOpen": 0.12, **_both(mouthSmile=0.32, mouthStretch=0.4, mouthLowerDown=0.35, mouthUpperUp=0.25)},
    "oh": {"jawOpen": 0.36, "mouthFunnel": 0.45, "mouthPucker": 0.35},
    "oo": {"jawOpen": 0.14, "mouthFunnel": 0.3, "mouthPucker": 0.8},
    "m b p": {"jawOpen": 0.08, "mouthClose": 0.08, "mouthRollUpper": 0.2, "mouthRollLower": 0.25, **_both(mouthPress=0.35)},
    "f v": {"jawOpen": 0.1, "mouthRollLower": 0.6, **_both(mouthUpperUp=0.3)},
    "th": {"jawOpen": 0.2, "tongueOut": 0.3, **_both(mouthLowerDown=0.2, mouthUpperUp=0.15)},
    "l n t": {"jawOpen": 0.2, **_both(mouthLowerDown=0.25, mouthUpperUp=0.2, mouthStretch=0.1)},
    "s z": {"jawOpen": 0.05, **_both(mouthStretch=0.3, mouthLowerDown=0.4, mouthUpperUp=0.25)},
    "sh ch": {"jawOpen": 0.1, "mouthFunnel": 0.65, **_both(mouthLowerDown=0.2, mouthUpperUp=0.2)},
    "r w": {"jawOpen": 0.12, "mouthFunnel": 0.25, "mouthPucker": 0.5},
}
MOUTH_SHAPES = frozenset(n for m in MOUTHS.values() for n in m)


def other(name: str) -> str:
    """The same shape or dot on the body's other side."""
    if name in DOTS:
        return name[:-1] + {"l": "r", "r": "l"}[name[-1]] if DOTS[name].side else name
    for a, b in (SIDES, SIDES[::-1]):
        if name.endswith(a) and name not in ALONE:
            return name[: -len(a)] + b
    return name


def put(dot: str, x: float, y: float, both: bool = False) -> dict[str, float]:
    """The shapes of ``dot`` at (``x``, ``y``). ``both``: the other side does the same; eyes look the same way, all else mirrors."""
    d, at = DOTS[dot], (x, y)
    out: dict[str, float] = {n: 0.0 for n in d.shapes}
    for way, (axis, sign) in WAYS.items():
        for n in getattr(d, way):
            out[n] = max(out[n], float(np.clip(sign * at[axis], 0.0, 1.0)))
    if both and d.side:
        mirrored = put(other(dot), x if dot.startswith("eye_") else -x, y)
        out = {**mirrored, **out}
    return out


def read(dot: str, weights: dict[str, float]) -> tuple[float, float]:
    """Where ``dot`` stands on a face with these shapes on."""
    d, at = DOTS[dot], [0.0, 0.0]
    for way, (axis, sign) in WAYS.items():
        got = [weights.get(n, 0.0) for n in getattr(d, way)]
        at[axis] += sign * float(np.mean(got)) if got else 0.0
    return at[0], at[1]


def places(face) -> dict[str, int]:
    """{dot: the point of ``face`` it sits on}, found from what the face's own shapes move."""
    shapes, rest = face.shapes.reshape(len(face.names), -1, 3), face.rest
    eyes = face.sockets()
    apart = float(np.linalg.norm(eyes[0] - eyes[1]))
    skin = np.ones(len(rest), bool)
    for ball, *_ in face.eyes:
        skin[ball] = False
    front = rest[:, 1]  # the face looks along -Y

    def middle(*names) -> np.ndarray | None:
        w = sum((shapes[face.index[n]].astype(float) ** 2).sum(1) for n in names if n in face.index) * skin
        return w @ rest / w.sum() if np.sum(w) > 0 else None

    def nearest(at) -> int:
        """The skin point seen at ``at`` from the front."""
        d = np.hypot(rest[:, 0] - at[0], rest[:, 2] - at[2]) + 1e3 * ~skin
        near = np.nonzero(d < d.min() + 0.03 * apart)[0]
        return int(near[front[near].argmin()])

    out = {}
    for k, s in enumerate(SIDES):
        out_way, c, i = (1.0 if s == "Left" else -1.0), eyes[k], s[0].lower()
        nose, brow = middle(f"noseSneer{s}"), middle(f"browOuterUp{s}")
        smile = middle(f"mouthSmile{s}", f"mouthFrown{s}")
        out |= {
            f"brow_{i}": nearest(brow if brow is not None else c + [0.15 * apart * out_way, 0, 0.35 * apart]),
            f"lid_{i}": nearest(c + [0, 0, 0.13 * apart]),
            f"low_lid_{i}": nearest(c - [0, 0, 0.15 * apart]),
            f"eye_{i}": int(face.eyes[k][0][rest[face.eyes[k][0], 1].argmin()]) if len(face.eyes[k][0]) else nearest(c),
            f"nose_{i}": nearest([0.24 * apart * out_way, 0, (nose if nose is not None else c)[2] - 0.35 * apart]),
            f"cheek_{i}": nearest(c + [0.25 * apart * out_way, 0, -0.55 * apart]),
            f"corner_{i}": nearest([1.0 * smile[0], 0, smile[2]] if smile is not None else c - [0, 0, 1.1 * apart]),
        }
    up, low, chin = middle("mouthRollUpper", "mouthShrugUpper"), middle("mouthRollLower", "mouthShrugLower"), face.index.get("jawOpen")
    mid = 0.5 * (eyes[0] + eyes[1])
    lips = [mid - [0, 0, 1.0 * apart] if up is None else up, mid - [0, 0, 1.15 * apart] if low is None else low]
    brows = middle("browInnerUp")
    out["brows"] = nearest([0, 0, (brows if brows is not None else mid + [0, 0, 0.35 * apart])[2]])
    out["upper_lip"], out["lower_lip"] = (nearest([0, 0, p[2] + d * apart]) for p, d in zip(lips, (0.06, -0.06), strict=True))
    out["mouth"] = nearest([0, 0, 0.5 * (lips[0][2] + lips[1][2])])
    far = rest[np.linalg.norm(shapes[chin], axis=1).argmax()] if chin is not None else mid - [0, 0, 1.7 * apart]
    out["jaw"] = nearest([0, 0, min(far[2], lips[1][2] - 0.3 * apart)])
    return out


__all__ = ["DOTS", "MOUTHS", "MOUTH_SHAPES", "SLIDERS", "Dot", "other", "paired", "places", "put", "read"]
