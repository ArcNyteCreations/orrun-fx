# SPDX-License-Identifier: GPL-3.0-or-later
"""The size of a person's hand, from measured people and the heritable hand traits. The skeleton (``grown.skeleton``) and
the people creator (``grown.creator``) scale the hand's bones by it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ANSUR II (2012 US Army anthropometric survey, public domain): 5th and 95th percentiles in cm as published in the
# survey's summary tables (Gordon et al. 2014), read from the ANSUR II data explorer. Means are the mid-points and
# SDs (p95 - p5) / 3.29 (normal). Hand length: wrist crease to the middle fingertip; hand breadth: across the
# knuckles II-V; palm length: wrist crease to the middle finger's palmar base crease.
_P = {
    "female": {
        "hand_length": (16.5, 19.9),
        "hand_breadth": (7.2, 8.5),
        "hand_circumference": (17.3, 20.2),
        "palm_length": (10.0, 11.9),
        "wrist_circumference": (14.2, 16.8),
    },
    "male": {
        "hand_length": (17.7, 21.0),
        "hand_breadth": (8.1, 9.6),
        "hand_circumference": (19.5, 23.0),
        "palm_length": (10.7, 12.7),
        "wrist_circumference": (16.2, 19.1),
    },
}
ANSUR = {s: {k: ((a + b) / 200.0, (b - a) / 329.0) for k, (a, b) in d.items()} for s, d in _P.items()}
STATURE = {"female": (1.628, 0.064), "male": (1.756, 0.069)}  # same survey, m
HAND_STATURE_R = 0.70  # hand length vs stature (adult correlations in the literature are about 0.6-0.8)
BREADTH_LENGTH_R = 0.55  # hand breadth vs hand length
DIGIT_RATIO = {"female": (0.965, 0.03), "male": (0.947, 0.03)}  # 2D:4D, Manning's population figures


@dataclass
class HandParams:
    """A hand's measured sizes (m) and its 2D:4D digit ratio."""

    hand_length: float = ANSUR["male"]["hand_length"][0]
    hand_breadth: float = ANSUR["male"]["hand_breadth"][0]
    digit_ratio: float = DIGIT_RATIO["male"][0]
    sex: float = 1.0  # 0 female .. 1 male (picks the ANSUR reference)


def _ref(sex: float, name: str) -> tuple[float, float]:
    f, m = ANSUR["female"][name], ANSUR["male"][name]
    s = float(np.clip(sex, 0.0, 1.0))
    return f[0] + s * (m[0] - f[0]), f[1] + s * (m[1] - f[1])


def reference(sex: float, name: str) -> tuple[float, float]:
    """ANSUR II mean and SD of a hand measure (m) for a sex value (0 female .. 1 male, interpolated)."""
    if name == "digit_ratio":
        s = float(np.clip(sex, 0.0, 1.0))
        f, m = DIGIT_RATIO["female"], DIGIT_RATIO["male"]
        return f[0] + s * (m[0] - f[0]), f[1]
    if name == "stature":
        s = float(np.clip(sex, 0.0, 1.0))
        f, m = STATURE["female"], STATURE["male"]
        return f[0] + s * (m[0] - f[0]), f[1] + s * (m[1] - f[1])
    return _ref(sex, name)


def hand_params(sex: float = 1.0, stature: float | None = None, traits: dict | None = None) -> HandParams:
    """A member's hand parameters from its sex, stature (m) and heritable hand traits (``hand_skeleton_traits``):
    hand length follows stature (correlation ``HAND_STATURE_R``) plus its own heritable part; breadth follows
    length plus its own part."""
    t = traits or {}
    zs = 0.0
    if stature is not None:
        m, s = reference(sex, "stature")
        zs = (float(stature) - m) / s
    zl = float(t.get("hand_length", 0.0))
    zb = float(t.get("hand_breadth", 0.0))
    zlen = HAND_STATURE_R * zs + np.sqrt(1 - HAND_STATURE_R**2) * zl
    zbr = BREADTH_LENGTH_R * zlen + np.sqrt(1 - BREADTH_LENGTH_R**2) * zb
    lm, ls = reference(sex, "hand_length")
    bm, bs = reference(sex, "hand_breadth")
    dm, _ds = reference(sex, "digit_ratio")
    return HandParams(
        hand_length=lm + ls * zlen,
        hand_breadth=bm + bs * zbr,
        digit_ratio=float(t.get("digit_ratio", dm)),
        sex=float(sex),
    )


def hand_skeleton_traits():
    """The heritable hand traits (``orrunfx.character.core.family.species.TraitSpec``), appended last to the human species so
    founders drawn from a seed keep every older trait's draw. Heritabilities from twin studies: hand and finger
    lengths about 0.8 (bone lengths are among the most heritable body measures), breadth about 0.7, the 2D:4D
    ratio 0.66 (Paul et al. 2006), soft tissue (fat) about 0.5. Sizes are in SDs: stature carries most of hand
    length (``hand_params``). Nothing reads the finger-bone shapes and the soft tissue any more: they stay in the list so
    the traits after them keep their draws."""
    from ..family.species import TraitSpec

    return {
        "hand_length": TraitSpec(
            "hand_length", "scalar", 0.80, "Hand length (own part, SD)", 0.2, mean=0.0, sigma=1.0, low=-3.0, high=3.0
        ),
        "hand_breadth": TraitSpec(
            "hand_breadth", "scalar", 0.70, "Hand breadth (own part, SD)", 0.2, mean=0.0, sigma=1.0, low=-3.0, high=3.0
        ),
        "digit_ratio": TraitSpec(
            "digit_ratio",
            "scalar",
            0.66,
            "Index to ring finger ratio (2D:4D)",
            0.3,
            mean=0.956,
            sigma=0.03,
            low=0.85,
            high=1.07,
        ),
        "finger_bones_1": TraitSpec(
            "finger_bones_1", "scalar", 0.75, "Finger bone shape 1 (SD)", 0.3, mean=0.0, sigma=1.0, low=-2.5, high=2.5
        ),
        "finger_bones_2": TraitSpec(
            "finger_bones_2", "scalar", 0.75, "Finger bone shape 2 (SD)", 0.3, mean=0.0, sigma=1.0, low=-2.5, high=2.5
        ),
        "finger_bones_3": TraitSpec(
            "finger_bones_3", "scalar", 0.75, "Finger bone shape 3 (SD)", 0.3, mean=0.0, sigma=1.0, low=-2.5, high=2.5
        ),
        "hand_tissue": TraitSpec(
            "hand_tissue", "scalar", 0.50, "Hand soft tissue (SD)", 0.4, mean=0.0, sigma=1.0, low=-2.5, high=2.5
        ),
    }
