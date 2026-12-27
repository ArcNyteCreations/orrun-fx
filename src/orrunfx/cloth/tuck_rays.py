# SPDX-License-Identifier: GPL-3.0-or-later
"""The rays cloth/tuck.py casts at skin and cloth. Apart from it, so that a scene without fitted outfits needs no Warp."""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

from ..core.limits import index32


@wp.kernel
def _first(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), n: wp.array(dtype=wp.vec3), start: wp.array(dtype=wp.float32), far: wp.float32,
           out: wp.array(dtype=wp.float32)):  # fmt: skip
    i = wp.tid()
    q = wp.mesh_query_ray(mesh, x[i] - n[i] * start[i], n[i], start[i] + far)
    out[i] = -1.0
    if q.result:  # ty: ignore[missing-attribute]
        out[i] = q.t  # ty: ignore[missing-attribute]


def hits(x: np.ndarray, n: np.ndarray, start: np.ndarray, far: float, cloth: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Along each point's normal, from ``start`` beneath it to ``far`` above it: how far to the first cloth (-1: none)."""
    at: Any = wp.array(cloth.astype(np.float32), dtype=wp.vec3, device="cpu")
    mesh = wp.Mesh(points=at, indices=wp.array(index32(tris).ravel(), dtype=wp.int32, device="cpu"))
    out = wp.zeros(len(x), dtype=wp.float32, device="cpu")
    wp.launch(_first, dim=len(x), device="cpu", outputs=[out],
              inputs=[mesh.id, wp.array(x.astype(np.float32), dtype=wp.vec3, device="cpu"), wp.array(n.astype(np.float32), dtype=wp.vec3, device="cpu"),
                      wp.array(start.astype(np.float32), dtype=wp.float32, device="cpu"), far])  # fmt: skip
    return out.numpy().astype(float)


@wp.kernel
def _through(both: wp.uint64, x: wp.array(dtype=wp.vec3), d: wp.vec3, skin: wp.int32, within: wp.float32,
             out: wp.array(dtype=wp.int32)):  # fmt: skip
    i = wp.tid()
    q = wp.mesh_query_ray(both, x[i], d, 10.0)
    out[i] = -1
    if q.result and q.face < skin:  # ty: ignore[missing-attribute]
        # cloth inside the body: the ray meets it before it comes out of the skin again (an arm held in front of a cloak is no fault)
        behind = wp.mesh_query_ray(both, x[i] + d * (q.t + 1.0e-4), d, within)  # ty: ignore[missing-attribute]
        if behind.result and behind.face >= skin:  # ty: ignore[missing-attribute]
            out[i] = q.face  # ty: ignore[missing-attribute]


def comes_through(skin: np.ndarray, tris: np.ndarray, cloth: np.ndarray, cloth_tris: np.ndarray, x: np.ndarray, d: np.ndarray, within: float) -> np.ndarray:
    """The skin triangle that each ray from ``x`` along ``d`` sees lying in front of cloth it should be under (-1: none)."""

    def mesh(p, t):
        return wp.Mesh(points=wp.array(p.astype(np.float32), dtype=wp.vec3, device="cpu"),
                       indices=wp.array(index32(t).ravel(), dtype=wp.int32, device="cpu"))  # fmt: skip

    both = mesh(np.concatenate([skin, cloth]), np.concatenate([tris, cloth_tris + len(skin)]))
    out = wp.zeros(len(x), dtype=wp.int32, device="cpu")
    wp.launch(_through, dim=len(x), device="cpu", outputs=[out],
              inputs=[both.id, wp.array(x.astype(np.float32), dtype=wp.vec3, device="cpu"), wp.vec3(*map(float, d)), len(tris), within])  # fmt: skip
    return out.numpy()


@wp.kernel
def _inside(body: wp.uint64, x: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.float32)):
    i = wp.tid()
    q = wp.mesh_query_point_sign_winding_number(body, x[i], 1.0, 2.0, 0.5)
    out[i] = -1.0
    if q.result and q.sign < 0.0:  # ty: ignore[missing-attribute]
        out[i] = 1.0


def depth(points: np.ndarray, body: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """How deep each point lies inside the closed body (negative: how far outside)."""
    from scipy.spatial import KDTree

    if not len(points):
        return np.zeros(0)
    d = KDTree(np.concatenate([body, body[tris].mean(1)])).query(points)[0]
    mesh = wp.Mesh(points=wp.array(body.astype(np.float32), dtype=wp.vec3, device="cpu"),
                   indices=wp.array(index32(tris).ravel(), dtype=wp.int32, device="cpu"), support_winding_number=True)  # fmt: skip
    out = wp.zeros(len(points), dtype=wp.float32, device="cpu")
    wp.launch(_inside, dim=len(points), device="cpu", outputs=[out], inputs=[mesh.id, wp.array(points.astype(np.float32), dtype=wp.vec3, device="cpu")])
    return d * out.numpy()
