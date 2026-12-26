# SPDX-License-Identifier: GPL-3.0-or-later
"""Bodies grown from anatomy: heritable traits set the bones, soft tissue is built on them, and the skin is its own
layer wrapped over both (docs/characters/grown/README.md). Phase 1 grows the hand."""

from .hand import ANSUR, GrownHand, HandBones, HandParams, hand_params, hand_skeleton_traits
from .skeleton import GrownSkeleton, grow_skeleton, skeleton_traits

__all__ = [
    "ANSUR",
    "GrownHand",
    "GrownSkeleton",
    "HandBones",
    "HandParams",
    "grow_skeleton",
    "hand_params",
    "hand_skeleton_traits",
    "skeleton_traits",
]
