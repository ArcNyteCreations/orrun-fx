# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloth contact measures for GPU gates (from the cloth line-up of December 2026): cloth-cloth intersections, self and between
layers, and how deep cloth points sit inside closed colliders. Both read only positions and topology, so every cloth
backend is measured the same way."""

from __future__ import annotations

import numpy as np
import warp as wp


@wp.func
def _seg_tri(p: wp.vec3, q: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3) -> bool:
    d = q - p
    e1 = b - a
    e2 = c - a
    h = wp.cross(d, e2)
    det = wp.dot(e1, h)
    if wp.abs(det) < 1.0e-14:
        return False
    inv = 1.0 / det
    s = p - a
    u = inv * wp.dot(s, h)
    if u < 0.0 or u > 1.0:
        return False
    qq = wp.cross(s, e1)
    v = inv * wp.dot(d, qq)
    if v < 0.0 or u + v > 1.0:
        return False
    t = inv * wp.dot(e2, qq)
    return t > 0.0 and t < 1.0


@wp.kernel
def _edge_hits(mesh: wp.uint64, x: wp.array[wp.vec3], tri: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
               obj: wp.array[wp.int32], self_hit: wp.array[wp.int32], layer_hit: wp.array[wp.int32]):
    e = wp.tid()
    i = edges[e, 0]
    j = edges[e, 1]
    p = x[i]
    q = x[j]
    lo = wp.min(p, q)
    hi = wp.max(p, q)
    query = wp.mesh_query_aabb(mesh, lo, hi)
    t = int(0)
    while wp.mesh_query_aabb_next(query, t):
        a = tri[t, 0]
        b = tri[t, 1]
        c = tri[t, 2]
        if a == i or a == j or b == i or b == j or c == i or c == j:
            continue
        if _seg_tri(p, q, x[a], x[b], x[c]):
            if obj[a] == obj[i]:
                self_hit[e] = 1
            else:
                layer_hit[e] = 1


def intersections(x: np.ndarray, tri: np.ndarray, obj: np.ndarray, device: str = "cuda:0") -> dict:
    """Edges of the cloth that pass through a cloth triangle: same object (self) or another (layer). A clean
    simulation has zero of both."""
    tri = np.asarray(tri, np.int32)
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0).astype(np.int32)
    with wp.ScopedDevice(device):
        pts = wp.array(np.asarray(x, np.float32), dtype=wp.vec3)
        mesh = wp.Mesh(points=pts, indices=wp.array(tri.ravel(), dtype=wp.int32))
        s = wp.zeros(len(e), dtype=wp.int32)
        layer = wp.zeros(len(e), dtype=wp.int32)
        wp.launch(_edge_hits, len(e), [mesh.id, pts, wp.array(tri, dtype=wp.int32), wp.array(e, dtype=wp.int32),
                                       wp.array(np.asarray(obj, np.int32), dtype=wp.int32), s, layer])
        return {"self_edges": int(s.numpy().sum()), "layer_edges": int(layer.numpy().sum()), "edges": len(e)}


@wp.kernel
def _depth(mesh: wp.uint64, x: wp.array[wp.vec3], out: wp.array[float]):
    i = wp.tid()
    q = wp.mesh_query_point_sign_normal(mesh, x[i], 0.1)
    out[i] = 0.0
    if q.result and q.sign < 0.0:
        out[i] = wp.length(x[i] - wp.mesh_eval_position(mesh, q.face, q.u, q.v))


def body_depth(x: np.ndarray, body_pts: np.ndarray, body_tris: np.ndarray, device: str = "cuda:0") -> dict:
    """How deep cloth points are inside the closed colliders (planes and hair shells left out)."""
    if len(body_tris) == 0:
        return {"max_mm": 0.0, "share_over_1mm": 0.0}
    with wp.ScopedDevice(device):
        mesh = wp.Mesh(points=wp.array(np.asarray(body_pts, np.float32), dtype=wp.vec3),
                       indices=wp.array(np.asarray(body_tris, np.int32).ravel(), dtype=wp.int32))
        d = wp.zeros(len(x), dtype=float)
        wp.launch(_depth, len(x), [mesh.id, wp.array(np.asarray(x, np.float32), dtype=wp.vec3), d])
        d = d.numpy()
    return {"max_mm": float(d.max() * 1000), "share_over_1mm": float((d > 1e-3).mean())}


def cloth_mesh(cloth) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All garments and straps of a cloth solver as one mesh: points, triangles and each point's object index."""
    pts, _, tri, _ = cloth.surface()
    obj = [np.full(o["count"], i) for i, (n, o) in enumerate(cloth.objects.items())
           if o.get("kind") in ("garment", "strap") and not n.startswith("__")]
    return pts, tri, np.concatenate(obj) if obj else np.zeros(0, int)
