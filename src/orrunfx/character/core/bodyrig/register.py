# SPDX-License-Identifier: GPL-3.0-or-later
"""Lay the fitted template's skin exactly on the target's (non-rigid ICP, Amberg et al. 2007, with a Laplacian on the
move instead of affine frames), then read the joints off the skin rings around them."""

from __future__ import annotations

import numpy as np

from .mesh import Surface, vertex_normals
from .template import Template, ring_weights

STIFF = (30.0, 10.0, 3.0, 1.0)


def _laplacian(faces: np.ndarray, n: int):
    from scipy.sparse import coo_matrix, diags, identity

    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    return identity(n, format="csr") - diags(1.0 / np.maximum(np.asarray(A.sum(1)).ravel(), 1.0)) @ A


def register(points: np.ndarray, faces: np.ndarray, target: Surface, reach: np.ndarray) -> np.ndarray:
    """``points`` (a fitted template) moved onto ``target``. ``reach`` (n,): how far each point may look for skin (short
    on fingers). Points with no skin facing the same way within reach follow their neighbours."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import splu

    n = len(points)
    L = _laplacian(faces, n)
    K = (L.T @ L).tocsc()
    move = np.zeros_like(points)
    for alpha in STIFF:
        for _ in range(2):
            x = points + move
            vn = vertex_normals(x, faces)
            tri, w, d, agree = target.closest(x, vn, turn=0.01)
            hit = np.einsum("nk,nkd->nd", w, target.v[target.f[tri]])
            ok = (d < reach) & (agree > 0.6)
            c = np.where(ok, 1.0, 0.0)
            A = (alpha * K + diags(c + 1e-6)).tocsc()
            move = splu(A).solve(c[:, None] * (hit - points) + 1e-6 * move)
    return points + move


def place_joints(t: Template, fitted_points, fitted_joints, turned, skin) -> tuple[np.ndarray, np.ndarray]:
    """Joints (J, 3) and frames (J, 3, 3: turn from the template's rest) on the registered ``skin``.

    Each joint takes the similarity that carries its fitted skin ring onto the registered ring; a joint with no ring
    of its own keeps its place along its bone. Then each frame is turned (shortest arc) so the bone still points at its
    child."""
    R = ring_weights(t.dense_weights(), t.below)
    J = len(t.names)
    out = fitted_joints.copy()
    has = np.zeros(J, bool)
    for j in range(J):
        w = np.where(R[:, j] > 0.05, R[:, j], 0.0)
        # only the ring near this joint: a shoulder also blends skin far down the back
        near = np.linalg.norm(fitted_points - fitted_joints[j], axis=1)
        if (w > 0).sum() < 12:
            continue
        lim = 1.5 * np.median(np.sort(near[w > 0])[: max(12, (w > 0).sum() // 2)])
        w = np.where(near < lim, w, 0.0)
        if (w > 0).sum() < 12:
            continue
        w /= w.sum()
        a0, b0 = w @ fitted_points, w @ skin
        a, b = fitted_points - a0, skin - b0
        U, S, Vt = np.linalg.svd((a * w[:, None]).T @ b)
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        Q = Vt.T @ D @ U.T
        k = np.trace(np.diag(S) @ D) / (w @ (a**2).sum(1))
        out[j] = k * Q @ (fitted_joints[j] - a0) + b0
        has[j] = True
    kids = [[c for c in range(J) if t.parents[c] == j] for j in range(J)]
    main = [_main_child(t, j, kids[j]) for j in range(J)]
    for j in range(J):  # no ring: along the parent's bone, or riding the parent
        p = t.parents[j]
        if has[j] or p < 0:
            continue
        m = main[p]
        base = fitted_joints[j] - fitted_joints[p]
        if m is not None and m != j and has[m]:
            bone = fitted_joints[m] - fitted_joints[p]
            u = base @ bone / max(bone @ bone, 1e-12)
            out[j] = out[p] + base + u * ((out[m] - out[p]) - bone)
        else:
            out[j] = out[p] + base
    frames = turned.copy()
    for j in range(J):
        m = main[j]
        if m is None:
            if t.parents[j] >= 0 and not has[j]:
                p = t.parents[j]
                frames[j] = frames[p] @ turned[p].T @ turned[j]
            continue
        a, b = fitted_joints[m] - fitted_joints[j], out[m] - out[j]
        if min(np.linalg.norm(a), np.linalg.norm(b)) > 1e-4:
            frames[j] = shortest_arc(a, b) @ turned[j]
    return out, frames


def _main_child(t: Template, j: int, kids: list[int]) -> int | None:
    """The joint this one's bone runs to: the child with the most joints under it (twist helpers never)."""
    kids = [k for k in kids if not t.names[k].endswith("_proc")]
    if not kids:
        return None
    if t.names[j][2:] == "wrist":
        return t.index(t.names[j][:2] + "middle1")
    if len(kids) > 1 and t.names[j] in ("root", "body_world"):
        return next((k for k in kids if "spine" in t.names[k]), kids[0])
    if t.names[j] == "c_head":
        return t.index("c_head_null")
    if t.names[j] == "c_spine3":
        return next((k for k in kids if "neck" in t.names[k]), kids[0])
    return max(kids, key=lambda k: int(t.below[:, k].sum()))


def shortest_arc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -1 + 1e-9:
        x = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        x /= np.linalg.norm(x)
        return 2 * np.outer(x, x) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def bone_sizes(t: Template, joints: np.ndarray, skin: np.ndarray) -> np.ndarray:
    """(J,) size of each joint's bones against the template's: the bone's length on limbs and fingers, the size of the
    skin around it on the head, trunk and feet (a skull or rib cage has no one length)."""
    J = len(t.names)
    pos = t.bind[:, :3, 3]
    D = np.clip(t.dense_weights() @ t.below, 0.0, 1.0)
    out = np.ones(J)
    for j in range(J):
        name, p = t.names[j], t.parents[j]
        m = _main_child(t, j, [c for c in range(J) if t.parents[c] == j])
        part = PART.get(name[2:] if name[:2] in ("l_", "r_") else name)
        if part:
            w = D[:, t.index(name[:2] + part if name[:2] in ("l_", "r_") else part)]
            if name in TRUNK:  # the trunk without its limbs
                w = w - D[:, [t.index(k) for k in ("l_uparm", "r_uparm", "c_neck", "l_upleg", "r_upleg")]].sum(1)
            w = np.maximum(w, 0.0)
            w = w / w.sum()
            a, b = t.points - w @ t.points, skin - w @ skin
            out[j] = np.sqrt((w @ (b**2).sum(1)) / (w @ (a**2).sum(1)))
        elif m is not None and np.linalg.norm(pos[m] - pos[j]) > 0.008:
            out[j] = np.linalg.norm(joints[m] - joints[j]) / np.linalg.norm(pos[m] - pos[j])
        elif p >= 0:
            out[j] = out[p]
    return out


TRUNK = ("root", "c_spine0", "c_spine1", "c_spine2", "c_spine3")
PART = {**dict.fromkeys(TRUNK, "root"), "c_head": "c_head", "c_jaw": "c_head",
        **dict.fromkeys(("talocrural", "subtalar", "transversetarsal", "ball"), "talocrural")}  # fmt: skip
