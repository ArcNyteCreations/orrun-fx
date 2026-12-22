"""Skin in a fold takes its muscle movement from the skin around it.

The skinned field puts each skin point back at its rest depth over the muscles, along the field's
normal. Inside a fold (the inside of an elbow, the back of a knee, an armpit, a closed palm) two
limbs' muscles press into each other: plain skinning leaves the point deep in the other limb, the
way out is long, and two neighbours can be sent to opposite sides of it. That showed as spots
thrown 20 to 35 mm.

:class:`FoldFill` trusts a point's movement while it is of a size real muscles make (all of it up
to ``FULL``, none past ``NONE``) and still goes along the skin's own normal as it did at rest. The
points it does not trust, and those within ``REACH`` radii of them, get the smoothest movement that
agrees with the trusted ones (a screened Poisson solve with cotangent weights, so it does not
depend on how finely the mesh is cut). Everything else stays exactly as the field left it.
"""

from __future__ import annotations

import numpy as np

RADIUS = 0.005  # metres over which movement is smoothed where it is replaced
FULL, NONE = 0.004, 0.010  # metres of movement trusted fully / not at all
TURN = (0.3, 0.7)  # how far the field normal's cosine to the skin may drop from rest: trusted / not
REACH = 3.0  # radii around an untrusted point that are solved with it


def available() -> bool:
    """SciPy solves it; a bare splatchar install (no SciPy) keeps the field's own movement."""
    from importlib.util import find_spec

    return find_spec("scipy") is not None


class FoldFill:
    def __init__(self, rest: np.ndarray, tris: np.ndarray, field_normals: np.ndarray):
        import scipy.sparse as sp

        v, f, n = np.asarray(rest, np.float64), np.asarray(tris, np.int64), len(rest)
        rows, cols, weights, area = [], [], [], np.zeros(n)
        for k in range(3):
            i, j, o = f[:, (k + 1) % 3], f[:, (k + 2) % 3], f[:, k]
            a, b = v[i] - v[o], v[j] - v[o]
            twice = np.linalg.norm(np.cross(a, b), axis=1)
            cot = np.clip((a * b).sum(1) / np.maximum(twice, 1e-14), 0.02, 20.0)  # positive: no overshoot
            rows.append(i), cols.append(j), weights.append(0.5 * cot)
            area += np.bincount(o, twice / 6.0, n)
        i, j, w = map(np.concatenate, (rows, cols, weights))
        self.stiff = sp.coo_matrix((np.r_[w, w, -w, -w], (np.r_[i, j, i, j], np.r_[i, j, j, i])), (n, n)).tocsr()
        self.area = np.maximum(area, 1e-12)
        self.tris = f
        self.rest = v
        self.corners = sp.csr_matrix((np.ones(f.size), (f.ravel(), np.repeat(np.arange(len(f)), 3))), (n, len(f)))
        self.along0 = np.einsum("ij,ij->i", np.asarray(field_normals), self._normals(v))

    def _normals(self, points: np.ndarray) -> np.ndarray:
        """``muscles.vertex_normals``, by a matrix made once: a drag asks for them at every mouse move."""
        a, b, c = (points[self.tris[:, k]] for k in range(3))
        u, v = b - a, c - a
        faces = np.stack([u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1], u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2],
                          u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]], 1)  # fmt: skip
        n = self.corners @ faces
        return n / np.maximum(np.sqrt(np.einsum("ij,ij->i", n, n)), 1e-12)[:, None]

    def __call__(self, anchors: np.ndarray, points: np.ndarray, normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(points, normals) with the folds filled in, from the skinned ``anchors`` and where the field put them."""
        import scipy.sparse as sp
        from scipy.sparse.linalg import splu
        from scipy.spatial import cKDTree

        move, skin = points - anchors, self._normals(anchors)
        turned = self.along0 - np.einsum("ij,ij->i", normals, skin)
        trust = np.clip((TURN[1] - turned) / (TURN[1] - TURN[0]), 0.0, 1.0)
        trust *= np.clip((NONE - np.sqrt(np.einsum("ij,ij->i", move, move))) / (NONE - FULL), 0.0, 1.0)
        bad = np.nonzero(trust < 1.0)[0]
        if not len(bad):
            return points, normals
        lo, hi = self.rest[bad].min(0) - REACH * RADIUS, self.rest[bad].max(0) + REACH * RADIUS
        maybe = np.nonzero(((self.rest >= lo) & (self.rest <= hi)).all(1))[0]
        near = cKDTree(self.rest[bad]).query(self.rest[maybe], distance_upper_bound=REACH * RADIUS)[0]
        free = maybe[np.isfinite(near)]
        rows = RADIUS**2 * self.stiff[free]
        w = self.area[free] * (trust[free] + 1e-4)
        held = move.copy()
        held[free] = 0.0
        rhs = w[:, None] * move[free] - rows @ held
        move = move.copy()
        move[free] = splu((rows[:, free] + sp.diags(w)).tocsc()).solve(rhs)
        n = trust[:, None] * normals + (1.0 - trust[:, None]) * skin
        return anchors + move, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
