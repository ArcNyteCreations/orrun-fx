# SPDX-License-Identifier: GPL-3.0-or-later
"""Skin that creases as a face moves: Character Creator's moving wrinkle maps (docs/plans/wrinkle-maps.md).

A Character Creator 4 head can bring three more skins, each a whole set of colour, bump and roughness pictures with some of
the face's creases in it: 1 a raised brow, shut eyes, a pucker; 2 a frown, a sneer; 3 a smile. Each crease is a rule: a soft
region of one of the skins that face shapes bring in. This module holds the rules (``DRIVERS``), where on the head each
one is (``region``), and what a face makes of them at each point of the skin (``amounts``, ``gains``). ``cc_look`` reads
the pictures, ``skin_detail`` stores what they change, and the renderer adds that by the gains.

Which shape drives what, how far, and where are facts read from Character Creator's own settings, not its files: none of
those are shipped. Where Character Creator is installed, ``installed_masks`` reads its own soft edges from there."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

SETS = 3
# What the user can set, each 0 to 2 times the file's strength and with a curve of 0.25 to 2 (above 1: later): the regions
# and the rules in them (without their side)
REGIONS = {
    "brow_raise": ("browRaiseInner", "browRaiseOuter", "browRaiseCorrection"),
    "brow_drop": ("browsDown", "browsLateral"),
    "blink": ("blink",),
    "squint": ("squintInner",),
    "nose": ("noseWrinkler",),
    "cheek_raise": ("cheekRaiseInner", "cheekRaiseOuter", "cheekRaiseUpper"),
    "nose_crease": ("noseCrease", "smileNoseCrease"),
    "purse_lips": ("purse_U", "purse_D", "lips1_U", "lips1_D"),
    "smile": ("smile", "lips3_U", "lips3_D"),
    "mouth_stretch": ("mouthStretch",),
    "chin": ("chinRaise",),
    "jaw": ("jawOpen",),
    "neck": ("neckStretch",),
}
STRENGTH_RANGE, CURVE_RANGE = (0.0, 2.0), (0.25, 2.0)
_REGION_OF = {r: k for k, rs in REGIONS.items() for r in rs}

# {our shape without its side: {rule: how far a full shape brings it in}}; a rule without a side of its own is on both. The
# lips are in skins 1 and 3, so theirs say which: lips1, lips3.
DRIVERS: dict[str, dict[str, float]] = {
    "browInnerUp": {"browRaiseInner": 1.0, "browsLateral": 0.03},
    "browOuterUp": {"browRaiseOuter": 1.0},
    "browDown": {"browsDown": 0.1, "browsLateral": 1.0},
    "eyeBlink": {"blink": 1.0, "squintInner": 0.3},
    "eyeSquint": {"squintInner": 1.0},
    "eyeLookDown": {"blink": 1.0},
    "cheekSquint": {"cheekRaiseInner": 1.0, "cheekRaiseOuter": 1.0, "cheekRaiseUpper": 1.0},
    "noseSneer": {"browsDown": 0.7, "browsLateral": 0.6, "noseWrinkler": 1.0},
    "jawOpen": {"jawOpen": 1.0},
    "jaw": {"neckStretch": 1.0},
    "mouth": {"smile": 0.8, "cheekRaiseOuter": 0.6},
    "mouthSmile": {"cheekRaiseInner": 0.6, "cheekRaiseOuter": 0.6, "smile": 1.0, "lips3_U": 1.0, "lips3_D": 1.0, "smileNoseCrease": 0.7},
    "mouthDimple": {"cheekRaiseInner": 0.15, "cheekRaiseOuter": 0.15, "smile": 0.3, "lips3_U": 0.3, "lips3_D": 0.3},
    "mouthStretch": {"mouthStretch": 1.0},
    "mouthFrown": {"mouthStretch": 1.0},
    "mouthPucker": {"purse_U": 1.0, "purse_D": 1.0, "lips1_U": 1.0, "lips1_D": 1.0, "chinRaise": 0.5},
    "mouthUpperUp": {"noseCrease": 1.0},
    "mouthShrugLower": {"chinRaise": 1.0},
}  # fmt: skip
_BOTH_LIPS = {f"lips1_{x}": 0.7 for x in "UD"}  # a mouth pulled to one side stretches both sides of the lips
ONE = ("jawOpen",)  # rules without a left and a right

# Where each rule is on the head picture: (first u, last u, first v, last v, width of the soft edge) of the left side's, u
# from the left and v from the top, 0 to 1; the right side's is its mirror. Measured
# where each is half in.
BOXES = {
    "blink": (0.525, 0.630, 0.323, 0.367, 0.013),
    "browRaiseInner": (0.500, 0.582, 0.174, 0.354, 0.047),
    "browRaiseOuter": (0.560, 0.727, 0.199, 0.373, 0.040),
    "chinRaise": (0.500, 0.576, 0.542, 0.631, 0.031),
    "jawOpen": (0.239, 0.762, 0.359, 0.854, 0.045),
    "purse_D": (0.536, 0.596, 0.520, 0.568, 0.025),
    "purse_U": (0.500, 0.608, 0.444, 0.523, 0.019),
    "squintInner": (0.501, 0.634, 0.355, 0.399, 0.017),
    "browsDown": (0.500, 0.644, 0.324, 0.370, 0.013),
    "browsLateral": (0.500, 0.706, 0.250, 0.381, 0.027),
    "mouthStretch": (0.498, 0.658, 0.517, 0.631, 0.031),
    "neckStretch": (0.496, 0.787, 0.567, 0.874, 0.060),
    "noseWrinkler": (0.498, 0.700, 0.357, 0.534, 0.020),
    "noseCrease": (0.552, 0.608, 0.442, 0.533, 0.016),
    "cheekRaiseInner": (0.537, 0.585, 0.368, 0.405, 0.016),
    "cheekRaiseOuter": (0.577, 0.723, 0.357, 0.472, 0.032),
    "cheekRaiseUpper": (0.579, 0.719, 0.307, 0.384, 0.026),
    "smile": (0.500, 0.693, 0.380, 0.595, 0.024),
    "lips_D": (0.499, 0.557, 0.512, 0.544, 0.010),
    "lips_U": (0.500, 0.555, 0.481, 0.513, 0.007),
}
# Character Creator's own picture of each region: (file, channel of the left side, of the right side)
MASKS: dict[str, tuple[str, int, int]] = {
    "blink": ("wm1_msk_01", 0, 1), "browRaiseInner": ("wm1_msk_01", 2, 3), "browRaiseOuter": ("wm1_msk_02", 0, 1),
    "chinRaise": ("wm1_msk_02", 2, 3), "jawOpen": ("wm1_msk_03", 0, 0), "purse_D": ("wm1_msk_03", 1, 2),
    "squintInner": ("wm1_msk_04", 1, 2), "browsDown": ("wm2_msk_01", 0, 1), "browsLateral": ("wm2_msk_01", 2, 3),
    "mouthStretch": ("wm2_msk_02", 0, 1), "neckStretch": ("wm2_msk_02", 2, 3), "noseWrinkler": ("wm2_msk_03", 0, 1),
    "noseCrease": ("wm2_msk_03", 2, 3), "cheekRaiseInner": ("wm3_msk_01", 0, 1), "cheekRaiseOuter": ("wm3_msk_01", 2, 3),
    "cheekRaiseUpper": ("wm3_msk_02", 0, 1), "smile": ("wm3_msk_02", 2, 3), "lips_D": ("wm13_msk_01", 0, 1),
    "lips_U": ("wm13_msk_01", 2, 3),
}  # fmt: skip
SPLIT_MASKS = {"purse_U": (("wm1_msk_03", 3), ("wm1_msk_04", 0))}  # left and right in two files
_SAME_PLACE = {"browRaiseCorrection": "browRaiseInner", "smileNoseCrease": "noseCrease",
               **{f"lips{k}_{x}": f"lips_{x}" for k in (1, 3) for x in "UD"}}  # fmt: skip


@dataclass(frozen=True)
class Rule:
    """One crease: the skin (0 to 2) it is painted in, its name as ``DRIVERS`` has it, and its side (L, R, or "" for one)."""

    skin: int
    name: str
    side: str

    @property
    def key(self) -> str:
        return f"{self.skin + 1}:{self.name}:{self.side}"

    @staticmethod
    def of(key: str) -> Rule:
        k, name, side = key.split(":")
        return Rule(int(k) - 1, name, side)


@dataclass
class Creases:
    """A head's moving wrinkles as a file brings them."""

    skins: list  # three ``look_read.Material``, or None where a skin's pictures are missing
    flows: list  # three (h, w) uint8 pictures, or None: how early each place creases, 255 first
    rules: dict[Rule, float] = field(default_factory=dict)  # each with the file's weight
    strength: float = 1.0  # ... and of all of them


def parse_rule(text: str) -> Rule | None:
    """``head_wm1_normal_head_wm13_lips_DL`` as a file lists it; None for one we don't know."""
    m = re.fullmatch(r"head_wm([123])_normal_head_wm\d+_(\w+)", text.strip())
    if m is None:
        return None
    skin, name, side = int(m[1]), m[2], ""
    if name not in ONE:
        if not re.search(r"[LR]$", name):
            return None
        name, side = name[:-1], name[-1]
        if name.startswith("lips"):
            name = f"lips{skin}{name[4:]}"
        name = name.rstrip("_")
    return Rule(skin - 1, name, side) if name in _REGION_OF else None


# -- where ----------------------------------------------------------------------------------------------------------
def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _oval(u, v, box) -> np.ndarray:
    u0, u1, v0, v1, soft = box
    hu, hv = 0.5 * (u1 - u0), 0.5 * (v1 - v0)
    d = np.hypot((u - 0.5 * (u0 + u1)) / hu, (v - 0.5 * (v0 + v1)) / hv)
    return _smooth((1.0 - d) * min(hu, hv) / soft + 0.5)


def region(rule: Rule, uv: np.ndarray, masks: dict | None = None) -> np.ndarray:
    """(n,) how much of ``rule`` is at the head picture's coordinates ``uv`` (n, 2; v down): from Character Creator's own
    ``masks`` (``installed_masks``) or, without them, a soft oval where the rule is."""
    name = _SAME_PLACE.get(rule.name, rule.name)
    if masks is not None:
        from ..unified.colour import bilinear

        right = int(rule.side == "R")
        if name in SPLIT_MASKS:
            file, ch = SPLIT_MASKS[name][right]
        else:
            file, *sides = MASKS[name]
            ch = sides[right]
        return bilinear(masks[file][..., ch : ch + 1], uv)[:, 0] / 255.0
    u, v = np.asarray(uv, np.float64).T
    if rule.side == "R":
        u = 1.0 - u
    box = BOXES[name]
    if not rule.side:  # round the mouth, not on it: the lips and the chin have rules of their own
        inner = (0.36, 0.64, 0.42, 0.62, box[4])
        return _oval(u, v, box) * (1.0 - _oval(u, v, inner))
    if box[0] > 0.502 or name == "purse_U":
        return _oval(u, v, box)
    # it reaches the middle of the face: one oval over both sides, shared out between them there
    return _oval(u, v, (1.0 - box[1], *box[1:])) * _smooth((u - 0.49) / 0.02)


def installed_masks() -> dict[str, np.ndarray] | None:
    """The region pictures of a Character Creator 4 or 5 on this computer, by the names ``MASKS`` uses; None without one, or
    when any is missing."""
    from .look_read import read_tga

    files = sorted({f for f, *_ in MASKS.values()} | {f for pair in SPLIT_MASKS.values() for f, _ in pair})
    for base in (os.environ.get("ProgramW6432"), os.environ.get("ProgramFiles")):
        for version in ("4", "5") if base else ():
            at = Path(base or "", "Reallusion", f"Character Creator {version}", "Program", "Assets", "ExternalFiles", "WrinkleResource", "WrinkleMasks")
            try:
                got = {f: read_tga(at / f"head_{f}.tga") for f in files}
            except (OSError, ValueError):
                continue
            if all(x.ndim == 3 and x.shape[2] == 4 for x in got.values()):
                return got
    return None


# -- how far --------------------------------------------------------------------------------------------------------
def settings_of(d: dict | None) -> dict[str, Any]:
    """A character's wrinkle settings, whole: ``strength`` of all, and by region (``REGIONS``) ``regions`` (strengths) and
    ``curves``. ValueError for what isn't one."""
    d = dict(d or {})

    def number(what: str, v, lo: float, hi: float) -> float:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
            raise ValueError(f"wrinkles: {what} must be {lo:g} to {hi:g}, not {v!r}")
        return float(v)

    if left := set(d) - {"strength", "regions", "curves"}:
        raise ValueError(f"wrinkles have no setting {', '.join(sorted(map(str, left)))}; there is strength, regions and curves")
    out: dict[str, Any] = {"strength": number("strength", d.get("strength", 1.0), *STRENGTH_RANGE)}
    for k, span in (("regions", STRENGTH_RANGE), ("curves", CURVE_RANGE)):
        got = d.get(k) or {}
        if not isinstance(got, dict) or set(got) - set(REGIONS):
            raise ValueError(f"wrinkles: {k} go by region: {', '.join(REGIONS)}")
        out[k] = {r: number(f"{k} of {r}", got.get(r, 1.0), *span) for r in REGIONS}
    return out


def amounts(rules: list[Rule], weights: np.ndarray, shapes: dict[str, float], settings: dict | None = None) -> np.ndarray:
    """(n,) how far in each of ``rules`` is for the face ``shapes`` ({ARKit name: 0 to 1}), at the file's ``weights`` and
    the user's ``settings``. Shapes that drive one rule add up. Where the file has a skin for a brow raised and
    drawn together at once, that one takes over from the two it is made of."""
    on: dict[tuple[str, str], float] = {}

    def add(rule: str, side: str, x: float) -> None:
        for s in ("",) if rule in ONE else (side,) if side else ("L", "R"):
            on[rule, s] = on.get((rule, s), 0.0) + x

    for shape, x in shapes.items():
        if not x > 0.0:
            continue
        side = "L" if shape.endswith("Left") else "R" if shape.endswith("Right") else ""
        stem = re.sub(r"(Left|Right)$", "", shape)
        for rule, k in DRIVERS.get(stem, {}).items():
            add(rule, side, k * x)
        if stem == "mouth":
            for rule, k in _BOTH_LIPS.items():
                add(rule, "", k * x)
    have = {(r.name, r.side) for r in rules}
    for s in "LR":
        if ("browRaiseCorrection", s) in have:
            pair = [("browRaiseInner", s), ("browsLateral", s)]
            both = min(on.get(p, 0.0) for p in pair)
            for p in pair:
                on[p] = on.get(p, 0.0) - both
            on["browRaiseCorrection", s] = both
    says = settings_of(settings)
    out = np.zeros(len(rules))
    for i, r in enumerate(rules):
        k = _REGION_OF[r.name]
        x = on.get((r.name, r.side), 0.0) * float(weights[i]) * says["regions"][k]
        out[i] = says["strength"] * x ** says["curves"][k] if x > 0.0 else 0.0
    return out


def gains(rules: list[Rule], amount: np.ndarray, masks: np.ndarray, flow: np.ndarray, settings: dict | None = None) -> np.ndarray:
    """(v, 3) how far each skin is in at each point: ``masks`` (v, n) of the rules there, ``flow`` (v, 3) how early each
    skin's creases come there, 0 to 1. Where it is 0 a crease holds back until the shape is nearly full.
    1 is the whole skin; the user's ``settings`` can ask for up to four times what it changes."""
    says = settings_of(settings)
    of = np.array([r.skin for r in rules], np.int64)
    asked = np.array([says["strength"] * says["regions"][k] ** says["curves"][k] for k in (_REGION_OF[r.name] for r in rules)])
    shape = np.divide(amount, asked, out=np.zeros(len(rules)), where=asked > 0.0)  # what the face alone asks for
    out = np.zeros((len(flow), SETS))
    for k in range(SETS):
        m, a = masks[:, of == k], amount[of == k]
        v = m @ shape[of == k]
        share = np.divide(m @ a, v, out=np.zeros(len(v)), where=v > 0.0)  # the user's strength there
        # rules that overlap stop at the whole skin; the user's strength then goes on what is left, below 1 as well as above
        v = np.minimum(v, 1.0) * np.minimum(share, STRENGTH_RANGE[1] ** 2)
        out[:, k] = v * np.clip(flow[:, k] + v, 0.0, 1.0)
    return out
