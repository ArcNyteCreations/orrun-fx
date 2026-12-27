# SPDX-License-Identifier: GPL-3.0-or-later
"""Forward kinematics and linear blend skinning (numpy reference, UsdSkel semantics)."""

from __future__ import annotations

import numpy as np

from .skeleton import Skeleton


def world_transforms(sk: Skeleton, local: np.ndarray) -> np.ndarray:
    """World matrices from parent-relative ones (J, 4, 4), column vectors."""
    local = np.asarray(local, np.float64)
    if getattr(sk, "collar", 0.0):
        local = local.copy()
        local[:, :3, :3] = sk.settle(local[:, :3, :3])
    out = np.empty_like(local)
    for i, p in enumerate(sk.parents):
        out[i] = local[i] if p < 0 else out[p] @ local[i]
    return out


def rotate_about_joint(sk: Skeleton, rotations: dict[str, np.ndarray]) -> np.ndarray:
    """Parent-relative transforms of the rest pose with extra 3x3 rotations applied in
    each named joint's own frame. Returns (J, 4, 4)."""
    local = sk.rest_local().copy()
    for name, R in rotations.items():
        i = sk.index(name)
        M = np.eye(4)
        M[:3, :3] = R
        local[i] = local[i] @ M
    return local


def lbs(
    points: np.ndarray, sk: Skeleton, joint_indices: np.ndarray, joint_weights: np.ndarray, world: np.ndarray
) -> np.ndarray:
    """Posed points: sum_k w_k (world_k @ inverse(bind_k)) p."""
    skin = np.einsum("jab,jbc->jac", world, np.linalg.inv(sk.bind))
    p = np.c_[np.asarray(points, np.float64), np.ones(len(points))]
    M = np.einsum("pk,pkab->pab", joint_weights, skin[joint_indices])
    return np.einsum("pab,pb->pa", M, p)[:, :3]


def axis_angle(axis, angle: float) -> np.ndarray:
    a = np.asarray(axis, np.float64)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def euler_xyz(deg) -> np.ndarray:
    """3x3 rotation from joint-local XYZ Euler angles in degrees (applied x, then y, then z)."""
    ax, ay, az = np.radians(np.asarray(deg, np.float64))
    return axis_angle([0, 0, 1], az) @ axis_angle([0, 1, 0], ay) @ axis_angle([1, 0, 0], ax)


WORLD = "@world"  # in a pose: the joints' own matrices, (J, 4, 4), instead of the angles (character/constraints.py)


def world_from_spec(ch, pose_spec: dict | None, amount: float = 1.0) -> np.ndarray:
    """Joint world matrices for ``{joint: [x, y, z] degrees}``, scaled by ``amount`` (0 = rest)."""
    sk = ch.skeleton
    spec = pose_spec or {}
    if WORLD in spec:
        return np.array(spec[WORLD], np.float64)
    local = rotate_about_joint(sk, {j: euler_xyz(np.asarray(d, np.float64) * amount) for j, d in spec.items()})
    return world_transforms(sk, local)


class PlainSkin:
    """A character's skin carried by its skeleton, with nothing simulated on top (linear blend skinning).

    The character solver drives it as it drives simulated flesh (``orrunfx.flesh.solver.TissueSolver``): ``set_pose``
    says where the joints are at the end of the frame, ``step_frame`` goes there."""

    def __init__(self, ch, fps: float = 24.0):
        self.body, self.skeleton, self.fps = ch.body, ch.skeleton, float(fps)
        self._rest = np.asarray(ch.body.points, np.float64)
        self._world: np.ndarray | None = None
        self._now = self._rest
        self._before: np.ndarray | None = None  # the frame before's points; None before the first frame
        self._started = False

    def set_pose(self, world: np.ndarray, activation: dict | None = None) -> None:
        self._world = np.asarray(world, np.float64)

    def step_frame(self) -> None:
        b, was = self.body, self._now
        if self._world is not None and b.joint_indices is not None:
            self._now = lbs(self._rest, self.skeleton, b.joint_indices, b.joint_weights, self._world)
        self._before, self._started = was if self._started else self._now, True

    def points(self) -> np.ndarray:
        return self._now

    def velocities(self) -> np.ndarray:
        """Metres a second over the last frame; none on the first."""
        return np.zeros_like(self._now) if self._before is None else (self._now - self._before) * self.fps

    def reset(self) -> None:
        self._now, self._before, self._started = self._rest, None, False

    def stats(self) -> dict:
        return {"particles": len(self._now), "max_slide_m": 0.0, "kinetic_energy": 0.0}
