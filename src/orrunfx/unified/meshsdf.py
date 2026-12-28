# SPDX-License-Identifier: GPL-3.0-or-later
"""Exact signed distance to a triangle mesh, for building brick stores from imported props.

The compiled core (native/orrunfx-core/src/mesh.rs) builds a bounding volume hierarchy over the triangles and
finds each point's closest point exactly; the sign comes from the angle-weighted pseudonormal of the closest
face, edge or vertex, so an open or double-sided mesh takes the sign of the side the point is on. Meshes are
welded first (``weld``: one index per position), or the seams of a UV split read as open edges.
"""

from __future__ import annotations

import json

import numpy as np

from ..core import native

WELD = 1e-7  # points closer than this fraction of the mesh's size (on a grid) are one point


def weld(points: np.ndarray, tris: np.ndarray, tol: float = WELD) -> tuple[np.ndarray, np.ndarray]:
    """One point per position (to ``tol`` of the mesh's size, snapped to a grid; the first point found keeps its
    exact position), triangles reindexed, triangles that lost a corner dropped."""
    return welded(points, tris, tol)[:2]


def welded(points: np.ndarray, tris: np.ndarray, tol: float = WELD) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``weld``, and which of ``tris`` each triangle left is."""
    P = np.ascontiguousarray(points, np.float64).reshape(-1, 3)
    if not len(P):
        return P, np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
    ext = float(np.max(P.max(0) - P.min(0))) or 1.0
    q = np.round((P - P.min(0)) / (tol * ext)).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    u = P[first]
    T = inv.reshape(-1)[np.asarray(tris, np.int64).reshape(-1, 3)]
    ok = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])
    return u, np.ascontiguousarray(T[ok]), np.flatnonzero(ok)


def program(mesh: int = 0) -> str:
    """The field program (``sdf_native``) that reads mesh ``mesh`` of the meshes passed beside it."""
    return json.dumps({"nodes": [{"kind": "mesh", "mesh": int(mesh), "xf": None}], "root": 0})


def _dot(a, b):
    return (a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]) + a[..., 2] * b[..., 2]


def _unit(a):
    ln = np.sqrt(_dot(a, a))
    safe = np.where(ln > 0, ln, 1.0)
    return np.where((ln > 0)[..., None], a / safe[..., None], 0.0)


def pseudonormals(V: np.ndarray, T: np.ndarray):
    """Unit face normals (m, 3), edge pseudonormals per triangle edge (m, 3 edges, 3), vertex pseudonormals."""
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    fn = _unit(np.cross(b - a, c - a))
    m = len(T)
    e0 = T
    e1 = np.roll(T, -1, axis=1)
    key = np.minimum(e0, e1) * len(V) + np.maximum(e0, e1)  # (m, 3)
    uk, inv = np.unique(key.ravel(), return_inverse=True)
    esum = np.zeros((len(uk), 3))
    # triangle by triangle, edge by edge: the order the core adds them in
    np.add.at(esum, inv, np.repeat(fn, 3, axis=0))
    en = esum[inv].reshape(m, 3, 3)
    vn = np.zeros((len(V), 3))
    o = V[T]  # (m, 3, 3)
    e1u = _unit(V[np.roll(T, -1, 1)] - o)
    e2u = _unit(V[np.roll(T, -2, 1)] - o)
    ang = np.arccos(np.clip(_dot(e1u, e2u), -1.0, 1.0))  # (m, 3)
    np.add.at(vn, T.ravel(), (fn[:, None, :] * ang[..., None]).reshape(-1, 3))
    return fn, en, vn


def _closest(p, a, b, c):
    """Ericson's closest point on triangles (a, b, c) to points p (all (k, 3)), and the feature code."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = _dot(ab, ap), _dot(ac, ap)
    bp = p - b
    d3, d4 = _dot(ab, bp), _dot(ac, bp)
    cp = p - c
    d5, d6 = _dot(ab, cp), _dot(ac, cp)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = 1.0 / ((va + vb) + vc)
        out = (a + ab * (vb * denom)[:, None]) + ac * (vc * denom)[:, None]
        feat = np.zeros(len(p), np.uint8)
        done = np.zeros(len(p), bool)

        def take(cond, q, f):
            nonlocal done
            s = cond & ~done
            out[s] = q[s]
            feat[s] = f
            done |= s

        take((d1 <= 0) & (d2 <= 0), a, 4)
        take((d3 >= 0) & (d4 <= d3), b, 5)
        take((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * (d1 / (d1 - d3))[:, None], 1)
        take((d6 >= 0) & (d5 <= d6), c, 6)
        take((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * (d2 / (d2 - d6))[:, None], 3)
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        take((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), b + (c - b) * w[:, None], 2)
    return out, feat


def distance(points: np.ndarray, tris: np.ndarray):
    """``distance(p) -> (m,)`` for a mesh (welded here). Returns (distance function, welded points, welded triangles)."""
    V, T = weld(points, tris)
    kept = native.core("SdfProgram").SdfProgram(program(0), [(V, T)])  # its search tree is built once, not at every call

    def run(p):
        return kept.eval(np.ascontiguousarray(np.asarray(p, np.float64).reshape(-1, 3)))

    return run, V, T
