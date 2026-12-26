# SPDX-License-Identifier: GPL-3.0-or-later
"""One skeleton schema for characters and mechanical rigs (docs/plans/rig-foundation.md).

Numpy only; never imports the character core (tests/core/test_skeleton_layering.py)."""

from .adapters import from_arrays, from_bvh, from_character, from_rig_spec, from_skeleton, side_of
from .body import AttachedBody, BodyMesh, attach_to_body, skin_points
from .rotation import dof_matrix, dofs_of_euler, euler_matrix, euler_of_dofs, euler_of_matrix
from .schema import Anchor, Attachment, Constraint, CorrectiveSet, Dof, Joint, Skeleton, SkeletonError


def world(skel: Skeleton, local) -> "object":
    """(J, 4, 4) world matrices of a parent-relative pose (``Skeleton.world``)."""
    return skel.world(local)


__all__ = [
    "Anchor", "AttachedBody", "Attachment", "BodyMesh", "Constraint", "CorrectiveSet", "Dof", "Joint", "Skeleton",
    "SkeletonError", "attach_to_body", "dof_matrix", "dofs_of_euler", "euler_matrix", "euler_of_dofs",
    "euler_of_matrix", "from_arrays", "from_bvh", "from_character", "from_rig_spec", "from_skeleton", "side_of",
    "skin_points", "world",
]  # fmt: skip
