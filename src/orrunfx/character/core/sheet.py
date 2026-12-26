# SPDX-License-Identifier: GPL-3.0-or-later
"""Field-riding skin: a sheet of skin particles, not mesh triangles.

The skin is a sheet of P particles with no faces. Each particle has a rest
position on the target shape (MHR's rest surface, or any body), a rest normal
(the field gradient), an anchor that follows the skeleton (linear blend skinning
weights), and neighbours for the sheet's own springs. The fat and skin solver
moves the particles over the combined field of bones, muscles and fat.

``ride`` is a numpy reference for the sheet itself, enough for spikes and tests:
each particle is held at its rest depth in the field and pulled along the surface
toward its anchor. The Warp solver in ``orrunfx.character.core.flesh`` is the real one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


K_NEIGHBOURS = 8
EDGE_NEIGHBOURS = 8  # phase 3's Jacobi XPBD wants 8 to 10


@dataclass
class SkinSheet:
    rest: np.ndarray  # (P, 3) metres, rest pose
    rest_normals: np.ndarray  # (P, 3) unit rest normals (field gradient)
    edges: np.ndarray  # (E, 2) neighbour pairs for the sheet's springs
    joint_indices: np.ndarray  # (P, k) anchor skinning
    joint_weights: np.ndarray  # (P, k)
    fat_depth: np.ndarray | None = None  # (P,) rest signed distance to the muscle/bone field
    pinned: np.ndarray | None = None  # (P,) bool, particles the solver must not move

    def __len__(self) -> int:
        return len(self.rest)


def triangle_areas(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    p = np.asarray(points, np.float64)[tris]
    return 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)


def sample_surface(
    points: np.ndarray, tris: np.ndarray, n: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """n area-weighted samples: (triangle index (n,), barycentric (n, 3)). Stratified per triangle
    (each gets floor or ceil of its share), so density is even with no Poisson clumping across triangles."""
    area = triangle_areas(points, tris)
    share = area / area.sum() * n
    count = np.floor(share).astype(np.int64)
    rest = n - count.sum()
    if rest > 0:
        frac = share - count
        extra = rng.choice(len(tris), size=rest, replace=False, p=frac / frac.sum())
        count[extra] += 1
    tri = np.repeat(np.arange(len(tris)), count)
    r1, r2 = rng.random(len(tri)), rng.random(len(tri))
    s = np.sqrt(r1)
    bary = np.stack([1 - s, s * (1 - r2), s * r2], 1)
    return tri, bary


def _vertex_normals(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    p = points[tris]
    fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n = np.zeros_like(points, dtype=np.float64)
    for c in range(3):
        np.add.at(n, tris[:, c], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _blend_weights(ji: np.ndarray, jw: np.ndarray, tris: np.ndarray, ti, bary, k: int = 8):
    """Skin weights at surface samples: barycentric blend of the corner weights, top k kept."""
    idx = ji[tris[ti]].reshape(len(ti), -1)  # (n, 3k)
    w = (jw[tris[ti]] * bary[:, :, None]).reshape(len(ti), -1)
    out_i = np.zeros((len(ti), k), np.int64)
    out_w = np.zeros((len(ti), k))
    for r in range(len(ti)):  # small k: merge duplicate joints per row
        acc: dict[int, float] = {}
        for j, v in zip(idx[r], w[r], strict=True):
            if v > 0:
                acc[int(j)] = acc.get(int(j), 0.0) + float(v)
        top = sorted(acc.items(), key=lambda kv: -kv[1])[:k]
        for c, (j, v) in enumerate(top):
            out_i[r, c], out_w[r, c] = j, v
    out_w /= np.maximum(out_w.sum(1, keepdims=True), 1e-12)
    return out_i, out_w


def knn_edges(rest: np.ndarray, normals: np.ndarray, k: int = EDGE_NEIGHBOURS, min_dot: float = 0.5) -> np.ndarray:
    """Unique neighbour pairs from rest-space nearest neighbours, never across sheets (fingers, lips)."""
    from scipy.spatial import cKDTree

    _, nb = cKDTree(rest).query(rest, k + 1)
    i = np.repeat(np.arange(len(rest)), k)
    j = nb[:, 1:].ravel()
    ok = np.einsum("ij,ij->i", normals[i], normals[j]) > min_dot
    e = np.sort(np.stack([i[ok], j[ok]], 1), 1)
    return np.unique(e, axis=0)


def seed_sheet(
    points: np.ndarray,
    tris: np.ndarray,
    spacing: float = 0.008,
    joint_indices: np.ndarray | None = None,
    joint_weights: np.ndarray | None = None,
    seed: int = 0,
    field=None,
    max_move: float = 0.02,
) -> SkinSheet:
    """Particles over a target surface at about ``spacing`` metres. The surface is used only here.

    With ``field`` (a posed body such as ``BodyField(ch).at_pose()``, anything with ``sdf``,
    ``gradient`` and ``project``), rest positions are moved onto the field's outer surface and
    take its normals, so parts authored on the field (implants, projected detail) sit at the
    skin. The mesh only says where skin exists; the field says where it is. Particles farther
    than ``max_move`` metres from the field (fingers merged by the blend, fit misses) stay on
    the mesh. Without ``field`` the rest is the mesh surface, offset from the field by the fit
    residual (2.4 mm RMS on the full body, about 6 mm at the back of the neck).
    """
    tris = np.asarray(tris, np.int64)
    n = int(round(triangle_areas(points, tris).sum() / (spacing * spacing)))
    ti, bary = sample_surface(points, tris, n, np.random.default_rng(seed))
    rest = np.einsum("nk,nki->ni", bary, np.asarray(points, np.float64)[tris[ti]])
    vn = _vertex_normals(np.asarray(points, np.float64), tris)
    nrm = np.einsum("nk,nki->ni", bary, vn[tris[ti]])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    if joint_indices is not None:
        ji, jw = _blend_weights(np.asarray(joint_indices), np.asarray(joint_weights, np.float64), tris, ti, bary)
    else:
        ji, jw = np.zeros((n, 1), np.int64), np.ones((n, 1))
    if field is not None:
        near = np.abs(field.sdf(rest)) < max_move
        if near.any():
            rest[near] = field.project(rest[near])
            g = field.gradient(rest[near])
            ok = np.einsum("ni,ni->n", g, nrm[near]) > 0  # keep the mesh normal where the field flips
            idx = np.flatnonzero(near)
            nrm[idx[ok]] = g[ok]
    return SkinSheet(rest, nrm, knn_edges(rest, nrm), ji, jw)


def _tangent(v: np.ndarray, n: np.ndarray) -> np.ndarray:
    return v - np.einsum("...i,...i->...", v, n)[..., None] * n


# ---------------------------------------------------------------- numpy reference sheet
def ride(
    sheet: SkinSheet,
    anchors: np.ndarray,
    sdf,
    gradient,
    start: np.ndarray | None = None,
    iterations: int = 30,
    edge_stiffness: float = 0.5,
    compress_stiffness: float = 0.1,
    slide_pull: float = 0.05,
    slide_slack: float = 0.004,
    limit_pull: float = 0.5,
    max_compression: float = 0.6,
) -> tuple[np.ndarray, np.ndarray]:
    """Quasi-static numpy reference of the phase 3 sheet (same step order as ``flesh.FleshSolver``,
    without inertia and damping, which a settled pose does not need):

    1. edges keep their rest lengths, firmly against stretch and softly against compression (Jacobi);
    2. depth: each particle moves along the field normal toward its rest fat depth. Depth is measured
       from the *rest point*: the anchor pushed along the field normal to the rest depth;
    3. slide: along the surface, a weak pull toward the rest point within ``slide_slack`` metres,
       a firm one beyond it (the rest pull that stops detail drifting);
    4. compression limit: never deeper than ``max_compression`` of the fat.

    ``anchors`` are the skinned rest particles; ``sdf`` and ``gradient`` describe the posed
    muscle-and-bone field. Returns (positions, normals = field gradient at the particles)."""
    anchors = np.asarray(anchors, np.float64)
    depth = sheet.fat_depth if sheet.fat_depth is not None else sdf(sheet.rest)
    ga = gradient(anchors)
    rest_point = anchors - (sdf(anchors) - depth)[:, None] * ga
    x = np.array(rest_point if start is None else start, np.float64)
    e = sheet.edges
    L0 = np.linalg.norm(sheet.rest[e[:, 1]] - sheet.rest[e[:, 0]], axis=1)
    deg = np.bincount(e.ravel(), minlength=len(x)).astype(np.float64)
    pinned = sheet.pinned if sheet.pinned is not None else np.zeros(len(x), bool)
    for _ in range(iterations):
        # 1. edges
        d = x[e[:, 1]] - x[e[:, 0]]
        L = np.linalg.norm(d, axis=1)
        k = np.where(L > L0, edge_stiffness, compress_stiffness)
        corr = (k * 0.5 * (L - L0) / np.maximum(L, 1e-12))[:, None] * d
        dx = np.zeros_like(x)
        np.add.at(dx, e[:, 0], corr)
        np.add.at(dx, e[:, 1], -corr)
        x += dx / np.maximum(deg, 1)[:, None] * 2
        # 2. depth
        g = gradient(x)
        x -= (sdf(x) - depth)[:, None] * g
        # 3. slide with slack
        t = _tangent(rest_point - x, g)
        tl = np.linalg.norm(t, axis=1)
        over = np.maximum(tl - slide_slack, 0) / np.maximum(tl, 1e-12)
        x += slide_pull * t + limit_pull * over[:, None] * t
        # 4. compression limit
        floor = depth * (1 - max_compression)
        s_now = sdf(x)
        deep = s_now < floor
        x[deep] += (floor[deep] - s_now[deep])[:, None] * g[deep]
        x[pinned] = rest_point[pinned]
    return x, gradient(x)
