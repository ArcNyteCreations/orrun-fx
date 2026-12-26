# SPDX-License-Identifier: GPL-3.0-or-later
"""Our skeleton, limits, bones and muscles on an imported body (PLAN.md section 9, plan doc D11).

:func:`attach_to_body` takes the template skeleton (MHR joints with Z-Anatomy bones, muscles, ligaments, organs
and anatomical limits) and a body mesh, moves each template joint to its place in that body (``joint_positions``,
from the body's own skeleton through ``joint_map`` or from a fit), and carries every attachment rigidly with its
joint: offsets stay in the joint's bind frame, so nothing is regenerated or reshaped. The body's rest mesh is
never written: the result holds the very same bytes (gate G5/M5).

Skin weights: the body's own (per vertex, up to 8) remapped onto template joint indices through ``joint_map``.
A body with neither skeleton nor weights gets both from its own shape first (``orrunfx.character.core.bodyrig.rig_mesh``, plan
docs/plans/import-body-rig.md) and comes here with ``joint_frames`` and ``joint_sizes`` as well. This module checks a
posed result (``mesh_volume``, ``edge_stretch``, ``inside``, over the poses in ``OWNER_JOINT_TEST``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import rotation as rot
from .schema import Skeleton, SkeletonError

OWNER_JOINT_TEST = {  # the owner's joint test (PLAN.md section 9): degrees about the joint's DOFs / Euler
    "elbow_90": ("elbow", 90.0),
    "knee_60": ("knee", 60.0),
    "shoulder_90": ("shoulder", 90.0),
    "fist": ("fist", 90.0),
}
VOLUME_TOLERANCE = 0.02  # posed volume within 2 % of rest
SUBTLE_TOLERANCE = 0.003  # metres: the most a bone/fat/muscle detail layer may move the base mesh (M7)


@dataclass
class BodyMesh:
    """An imported body: rest points (N, 3), triangles (F, 3), skin weights (N, K) on ``weight_joints`` names."""

    points: np.ndarray
    faces: np.ndarray
    joint_indices: np.ndarray | None = None
    joint_weights: np.ndarray | None = None
    weight_joints: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.points = np.asarray(self.points)
        self.faces = np.asarray(self.faces, np.int64).reshape(-1, 3)


@dataclass
class AttachedBody:
    skeleton: Skeleton  # template joints moved into the body, attachments riding them
    body: BodyMesh  # the same rest points, bytes untouched
    joint_indices: np.ndarray | None  # (N, K) indices into ``skeleton``
    joint_weights: np.ndarray | None
    unmatched: list[str]  # template joints the body gave no place for (kept where the template had them)


def attach_to_body(template: Skeleton, body: BodyMesh, joint_positions: dict[str, np.ndarray] | None = None,
                   joint_map: dict[str, str] | None = None, joint_frames: dict[str, np.ndarray] | None = None,
                   joint_sizes: dict[str, float] | None = None) -> AttachedBody:  # fmt: skip
    """Bind our joints (with their DOFs and limits), bones, muscles, ligaments and organs to ``body``.

    ``joint_positions``: ``{template joint: (3,) rest position in the body}``. ``joint_map``: ``{template joint:
    body weight-joint name}`` (identity names when None) for remapping the body's weights. A template joint with no
    position moves with its nearest positioned ancestor (it keeps its offset from it). The body's points are not
    copied or changed.

    ``joint_frames``: ``{template joint: (3, 3) world rotation of its bind frame in the body}``. A body standing in
    another rest pose (a T-pose) needs them: hinges, bones and muscles turn with their joint, and each limit is
    shifted so the same anatomical angle stops it (:func:`shift_limits`). ``joint_sizes``: ``{template joint: length
    of its bone in the body / in the template}``; the offsets and radii riding the joint are scaled by it as a whole,
    so a bone keeps its shape and still reaches the next joint."""
    sk = template.copy()
    pos = {k: np.asarray(v, np.float64) for k, v in (joint_positions or {}).items()}
    for k in pos:
        sk.index(k)
    B = sk.bind
    moved = B.copy()
    delta = np.zeros((len(sk), 3))
    unmatched = []
    for i, j in enumerate(sk.joints):
        if j.name in pos:
            delta[i] = pos[j.name] - B[i, :3, 3]
        elif j.parent >= 0:
            delta[i] = delta[j.parent]
            unmatched.append(j.name)
        else:
            unmatched.append(j.name)
        moved[i, :3, 3] = B[i, :3, 3] + delta[i]
    if joint_frames:
        for k, R in joint_frames.items():
            moved[sk.index(k), :3, :3] = np.asarray(R, np.float64)
        shift_limits(sk, B, moved)
    for i, j in enumerate(sk.joints):
        j.bind = moved[i]
    sk._reindex()
    if joint_sizes:
        _resize_attachments(sk, joint_sizes)
    ji = jw = None
    if body.joint_indices is not None and body.joint_weights is not None:
        jm = joint_map or {}
        inv = {v: k for k, v in jm.items()}
        lut = np.full(len(body.weight_joints), -1, np.int64)
        for b, bn in enumerate(body.weight_joints):
            tn = inv.get(bn, bn)
            if sk.has(tn):
                lut[b] = sk.index(tn)
        ji_b = np.asarray(body.joint_indices, np.int64)
        jw = np.asarray(body.joint_weights, np.float64).copy()
        ji = lut[ji_b]
        lost = (ji < 0) & (jw > 0)
        if lost.any():
            names = sorted({body.weight_joints[k] for k in np.unique(ji_b[lost])})
            raise SkeletonError(f"body weights name joints with no template joint: {names[:8]} (give joint_map)")
        ji = np.where(ji < 0, 0, ji)
    return AttachedBody(sk, body, ji, jw, unmatched)


def shift_limits(sk: Skeleton, before: np.ndarray, after: np.ndarray) -> None:
    """Limits of ``sk`` (relative to the rest pose ``before``, (J, 4, 4)) made relative to the rest pose ``after``.

    The new rest is the old one with each joint turned by some angles of its own hinges against the next joint above
    that has hinges; those angles are taken off min and max and added to ``rest``. The rest pose itself always stays
    allowed. A joint held in a pose outside its limits keeps that as its end stop."""
    for i, j in enumerate(sk.joints):
        dofs = [d for d in j.dofs if d.kind == "rot"]
        if not dofs:
            continue
        p = j.parent
        while p >= 0 and not sk.joints[p].dofs and sk.joints[p].parent >= 0:
            p = sk.joints[p].parent
        A0, A1 = (np.eye(3), np.eye(3)) if p < 0 else (before[p, :3, :3], after[p, :3, :3])
        turn = (A0.T @ before[i, :3, :3]).T @ (A1.T @ after[i, :3, :3])
        q = _hinge_angles([d.axis for d in dofs], turn)
        for d, a in zip(dofs, q, strict=True):
            d.min, d.max, d.rest = min(d.min - float(a), 0.0), max(d.max - float(a), 0.0), d.rest + float(a)


def _hinge_angles(axes, R: np.ndarray, hold: float = 0.03) -> np.ndarray:
    """Hinge angles (degrees) that come closest to rotation ``R``, preferring small ones: with an arm raised sideways
    two shoulder hinges line up, and without ``hold`` they would take large turns that cancel each other."""
    q = np.zeros(len(axes))
    for _ in range(60):
        r = (rot.dof_matrix(axes, q) - R).ravel()
        J = np.stack([(rot.dof_matrix(axes, q + e) - rot.dof_matrix(axes, q - e)).ravel() / 2e-3
                      for e in np.eye(len(axes)) * 1e-3], 1)  # fmt: skip
        k = np.radians(hold)
        step = -np.linalg.solve(J.T @ J + k**2 * np.eye(len(axes)), J.T @ r + k**2 * q)
        q = q + step * min(1.0, 30.0 / max(np.abs(step).max(), 1e-12))
        if np.abs(step).max() < 1e-7:
            break
    return q


def _resize_attachments(sk: Skeleton, sizes: dict[str, float]) -> None:
    for k in sizes:
        sk.index(k)
    for a in sk.attachments:
        ks = [np.full(len(an.points), float(sizes.get(an.joint, 1.0))) for an in a.anchors]
        for an, k in zip(a.anchors, ks, strict=True):
            an.points = an.points * k[:, None]
        if a.radii is not None:
            a.radii = a.radii * np.concatenate(ks)


# ------------------------------------------------------------------ skinning and checks
def skin_points(sk: Skeleton, points, joint_indices, joint_weights, world) -> np.ndarray:
    """Linear blend skinning: sum_k w_k (world_k @ inverse(bind_k)) p."""
    S = sk.skinning(world)
    p = np.c_[np.asarray(points, np.float64), np.ones(len(points))]
    M = np.einsum("pk,pkab->pab", np.asarray(joint_weights, np.float64), S[np.asarray(joint_indices)])
    return np.einsum("pab,pb->pa", M, p)[:, :3]


def mesh_volume(points, faces) -> float:
    p = np.asarray(points, np.float64)
    a, b, c = p[faces[:, 0]], p[faces[:, 1]], p[faces[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def edge_stretch(rest, posed, faces) -> float:
    """Largest edge length ratio posed / rest over the mesh (a tear shows as a huge ratio)."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    r = np.linalg.norm(np.asarray(rest, np.float64)[e[:, 0]] - np.asarray(rest, np.float64)[e[:, 1]], axis=1)
    q = np.linalg.norm(np.asarray(posed)[e[:, 0]] - np.asarray(posed)[e[:, 1]], axis=1)
    ok = r > 1e-9
    return float((q[ok] / r[ok]).max()) if ok.any() else 1.0


def inside(points, mesh_points, faces, chunk: int = 2048) -> np.ndarray:
    """(P,) bool: points inside a closed triangle mesh (generalised winding number > 0.5)."""
    P = np.asarray(points, np.float64)
    V = np.asarray(mesh_points, np.float64)
    A, Bv, C = V[faces[:, 0]], V[faces[:, 1]], V[faces[:, 2]]
    out = np.empty(len(P), bool)
    for s in range(0, len(P), chunk):
        q = P[s : s + chunk, None, :]
        a, b, c = A[None] - q, Bv[None] - q, C[None] - q
        la, lb, lc = (np.linalg.norm(x, axis=-1) for x in (a, b, c))
        det = np.einsum("pfi,pfi->pf", a, np.cross(b, c))
        den = la * lb * lc + np.einsum("pfi,pfi->pf", a, b) * lc + np.einsum("pfi,pfi->pf", b, c) * la \
            + np.einsum("pfi,pfi->pf", c, a) * lb  # fmt: skip
        w = np.arctan2(det, den).sum(1) / (2 * np.pi)
        out[s : s + chunk] = np.abs(w) > 0.5
    return out


def pose_rotations(sk: Skeleton, pose: dict[str, dict[str, float]]) -> dict[str, np.ndarray]:
    """``{joint: {dof name: degrees}}`` -> ``{joint: XYZ Euler degrees}`` through the joints' DOF axes."""
    out = {}
    for name, vals in pose.items():
        j = sk.joint(name)
        rd = [d for d in j.dofs if d.kind == "rot"]
        if not rd:
            raise SkeletonError(f"joint {name!r} has no rotational DOFs")
        unknown = set(vals) - {d.name for d in rd}
        if unknown:
            raise SkeletonError(f"joint {name!r} has no DOF {sorted(unknown)}; it has {[d.name for d in rd]}")
        out[name] = rot.euler_of_dofs([d.axis for d in rd], [vals.get(d.name, 0.0) for d in rd])
    return out


def clamp_to_limits(sk: Skeleton, pose: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """DOF values kept inside each DOF's [min, max] (the box part of the anatomical limits)."""
    out = {}
    for name, vals in pose.items():
        j = sk.joint(name)
        lim = {d.name: (d.min, d.max) for d in j.dofs}
        out[name] = {k: float(np.clip(v, *lim[k])) if k in lim else float(v) for k, v in vals.items()}
    return out


def limit_violations(sk: Skeleton, pose: dict[str, dict[str, float]], tol: float = 1e-9) -> list[str]:
    bad = []
    for name, vals in pose.items():
        for d in sk.joint(name).dofs:
            v = vals.get(d.name, 0.0)
            if v < d.min - tol or v > d.max + tol:
                bad.append(f"{name}.{d.name}={v:g} outside [{d.min:g}, {d.max:g}]")
    return bad


def subtle_layer(base, layer_offset, tol: float = SUBTLE_TOLERANCE) -> np.ndarray:
    """Base mesh plus a bone/fat/muscle detail offset capped at ``tol`` metres per point (owner rule M7: the layers
    add subtle detail on top of the base, never reshape it)."""
    off = np.asarray(layer_offset, np.float64)
    n = np.linalg.norm(off, axis=-1, keepdims=True)
    scale = np.minimum(1.0, tol / np.maximum(n, 1e-300))
    return np.asarray(base, np.float64) + off * scale
