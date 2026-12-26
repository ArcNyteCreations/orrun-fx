# SPDX-License-Identifier: GPL-3.0-or-later
"""Rotation math shared by every skeleton (numpy only; no character core import).

Convention everywhere in Orrastra: joint-local XYZ Euler degrees, ``R = Rz @ Ry @ Rx`` (x applied first), column
vectors (``M @ p``). A joint's degrees of freedom turn about their own axes (in the joint's bind frame) in list
order: ``R = R(axis_0, q_0) @ R(axis_1, q_1) @ ...`` (the character core's ``JointLimits`` rule).
"""

from __future__ import annotations

import numpy as np

ROTATION_ORDERS = ("xyz",)  # R = Rz Ry Rx; others are a later rotation-mode converter (plan D4)


def rodrigues(axis, ang_rad) -> np.ndarray:
    """(N, 3, 3) rotations about one unit axis by N angles (radians); a scalar angle gives (3, 3)."""
    a = np.asarray(axis, np.float64)
    a = a / max(np.linalg.norm(a), 1e-300)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    ang = np.asarray(ang_rad, np.float64)
    s, c = np.sin(ang)[..., None, None], np.cos(ang)[..., None, None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


_X, _Y, _Z = np.eye(3)


def euler_matrix(deg) -> np.ndarray:
    """(3, 3) from XYZ Euler degrees (R = Rz Ry Rx); (N, 3) -> (N, 3, 3)."""
    a = np.radians(np.asarray(deg, np.float64))
    return rodrigues(_Z, a[..., 2]) @ rodrigues(_Y, a[..., 1]) @ rodrigues(_X, a[..., 0])


def euler_of_matrix(R) -> np.ndarray:
    """XYZ Euler degrees of a rotation (inverse of :func:`euler_matrix`); (N, 3, 3) -> (N, 3). At gimbal lock
    (|y| = 90) z is 0 and x takes the whole turn about the locked axis."""
    R = np.asarray(R, np.float64)
    sy = np.clip(-R[..., 2, 0], -1.0, 1.0)
    ay = np.arcsin(sy)
    lock = np.abs(np.cos(ay)) < 1e-9
    ax = np.where(lock, np.arctan2(-R[..., 1, 2], R[..., 1, 1]), np.arctan2(R[..., 2, 1], R[..., 2, 2]))
    az = np.where(lock, 0.0, np.arctan2(R[..., 1, 0], R[..., 0, 0]))
    return np.degrees(np.stack([ax, ay, az], -1))


def dof_matrix(axes, deg) -> np.ndarray:
    """Rotation of a joint's DOFs: product of turns about ``axes`` (K, 3) by ``deg`` (..., K), in list order."""
    axes = np.asarray(axes, np.float64).reshape(-1, 3)
    d = np.asarray(deg, np.float64)
    R = np.broadcast_to(np.eye(3), (*d.shape[:-1], 3, 3)).copy()
    for k in range(len(axes)):
        R = R @ rodrigues(axes[k], np.radians(d[..., k]))
    return R


def dofs_of_euler(axes, euler_deg, iters: int = 30) -> np.ndarray:
    """DOF angles (degrees) whose rotation is closest to the XYZ Euler rotation(s), by Gauss-Newton on the
    matrix entries from zero (the character core's ``control.dofs_of`` rule, so both give the same answer)."""
    axes = np.asarray(axes, np.float64).reshape(-1, 3)
    E = np.asarray(euler_deg, np.float64)
    single = E.ndim == 1
    E = E.reshape(-1, 3)
    want = euler_matrix(E)
    n = len(axes)
    a = np.zeros((len(E), n))
    live = np.ones(len(E), bool)
    for _ in range(iters):
        idx = np.flatnonzero(live)
        if not len(idx):
            break
        ai = a[idx]
        r = (dof_matrix(axes, ai) - want[idx]).reshape(len(idx), 9)
        done = np.abs(r).max(1) < 1e-10
        live[idx[done]] = False
        idx, ai, r = idx[~done], ai[~done], r[~done]
        if not len(idx):
            break
        J = np.empty((len(idx), 9, n))
        for i in range(n):
            d = np.zeros(n)
            d[i] = 1e-4
            J[:, :, i] = ((dof_matrix(axes, ai + d) - dof_matrix(axes, ai - d)) / 2e-4).reshape(-1, 9)
        a[idx] = ai - np.einsum("nij,nj->ni", np.linalg.pinv(J), r)
    return a[0] if single else a


def euler_of_dofs(axes, deg) -> np.ndarray:
    """XYZ Euler degrees of a DOF pose (the character core's ``control.euler_of`` rule)."""
    return euler_of_matrix(dof_matrix(axes, deg))


def rigid(R=None, t=None) -> np.ndarray:
    M = np.eye(4)
    if R is not None:
        M[:3, :3] = R
    if t is not None:
        M[:3, 3] = t
    return M


def angular_velocity(R, dR) -> np.ndarray:
    """World angular velocity vector w of a rotation R with rate dR (dR = [w]x R)."""
    W = np.asarray(dR) @ np.swapaxes(np.asarray(R), -1, -2)
    return 0.5 * np.stack([W[..., 2, 1] - W[..., 1, 2], W[..., 0, 2] - W[..., 2, 0], W[..., 1, 0] - W[..., 0, 1]], -1)
