# SPDX-License-Identifier: GPL-3.0-or-later
"""Small mesh helpers: points inside a closed shape, points spread over a surface, thinning, volume."""

from __future__ import annotations

import numpy as np
import warp as wp


@wp.kernel
def _winding(mesh: wp.uint64, p: wp.array(dtype=wp.vec3), inside: wp.array(dtype=wp.int32)):
    q = wp.mesh_query_point_sign_winding_number(mesh, p[wp.tid()], 1.0e6)
    inside[wp.tid()] = wp.where(q.result and q.sign < 0.0, 1, 0)  # ty: ignore[missing-attribute]


def inside(mesh, pts) -> np.ndarray:
    """Which points lie inside ``mesh`` (vertices, faces); small holes in it do no harm."""
    v, f = mesh
    out = np.zeros(len(pts), bool)
    near = np.nonzero(((pts > v.min(0)) & (pts < v.max(0))).all(1))[0]
    if len(near):
        m = wp.Mesh(wp.array(np.asarray(v, np.float32), dtype=wp.vec3, device="cpu"),
                    wp.array(np.asarray(f, np.int32).ravel(), dtype=wp.int32, device="cpu"), support_winding_number=True)
        r = wp.zeros(len(near), dtype=wp.int32, device="cpu")
        p = wp.array(np.asarray(pts[near], np.float32), dtype=wp.vec3, device="cpu")
        wp.launch(_winding, len(near), [m.id, p, r], device="cpu")
        out[near] = r.numpy() > 0
    return out


def outsides(mesh, pts) -> np.ndarray:
    """How far each point is outside ``mesh``, 0 if it is inside [m]."""
    from ..character.core.bodyrig.mesh import Surface

    out, bare = np.zeros(len(pts)), ~inside(mesh, pts)
    if bare.any():
        out[bare] = Surface(*mesh).closest(pts[bare], np.zeros_like(pts[bare]))[2]
    return out


def outside(mesh, pts) -> float:
    """How far the farthest of the points outside ``mesh`` is from it, 0 if none is [m]."""
    return float(outsides(mesh, pts).max(initial=0.0))


def sample(mesh, n: int) -> np.ndarray:
    """``n`` points spread evenly over a surface (the same ones every time)."""
    v, f = mesh
    a, b, c = (np.asarray(v, float)[f[:, k]] for k in range(3))
    area = np.cumsum(np.linalg.norm(np.cross(b - a, c - a), axis=1))
    rng = np.random.default_rng(0)
    t = np.minimum(np.searchsorted(area, rng.random(n) * area[-1]), len(f) - 1)
    u, w = rng.random(n), rng.random(n)
    over = u + w > 1
    u, w = np.where(over, 1 - u, u)[:, None], np.where(over, 1 - w, w)[:, None]
    return a[t] + u * (b[t] - a[t]) + w * (c[t] - a[t])


def thin(p, spacing: float) -> np.ndarray:
    """Indices of points about ``spacing`` apart: the one nearest the middle of each filled box."""
    q = np.floor(p / spacing)
    far = np.linalg.norm(p / spacing - q - 0.5, axis=1)
    order = np.argsort(far, kind="stable")
    return np.sort(order[np.unique(q[order], axis=0, return_index=True)[1]])


def volume(v, f) -> float:
    a, b, c = (np.asarray(v, float)[f[:, k]] for k in range(3))
    return float((a * np.cross(b, c)).sum() / 6)


def filled(mesh, lo, step: float, dims) -> np.ndarray:
    """Which grid points (``lo + step * (i + 0.5)``) lie inside ``mesh``. Lines along all three axes count the walls they
    cross; two of the three decide, and a line that leaves through a hole in the skin has no say."""
    v, f = mesh
    q = (np.asarray(v, float) - lo) / step - 0.5 + 1e-4 * np.array([0.371, 0.593, 0.127])  # off the mesh's own grid lines
    votes = np.zeros(tuple(dims), np.int8)
    for ax in range(3):
        a, b = (ax + 1) % 3, (ax + 2) % 3
        t = q[f]
        u0, w0 = np.ceil(t[:, :, a].min(1)).astype(int), np.ceil(t[:, :, b].min(1)).astype(int)
        nu, nw = np.floor(t[:, :, a].max(1)).astype(int) - u0 + 1, np.floor(t[:, :, b].max(1)).astype(int) - w0 + 1
        n = np.maximum(nu, 0) * np.maximum(nw, 0)
        i = np.repeat(np.arange(len(f)), n)
        k = np.arange(len(i)) - np.repeat(np.cumsum(n) - n, n)
        u, w = u0[i] + k // np.maximum(nw[i], 1), w0[i] + k % np.maximum(nw[i], 1)
        p0, e1, e2 = t[i, 0], t[i, 1] - t[i, 0], t[i, 2] - t[i, 0]
        area = e1[:, a] * e2[:, b] - e1[:, b] * e2[:, a]
        du, dw = u - p0[:, a], w - p0[:, b]
        with np.errstate(divide="ignore", invalid="ignore"):
            r = (du * e2[:, b] - dw * e2[:, a]) / area
            s = (dw * e1[:, a] - du * e1[:, b]) / area
        hit = (r >= 0) & (s >= 0) & (r + s <= 1) & (u >= 0) & (w >= 0) & (u < dims[a]) & (w < dims[b])
        z = np.clip(np.ceil((p0[:, ax] + r * e1[:, ax] + s * e2[:, ax])[hit]), 0, dims[ax]).astype(int)
        cross = np.zeros((dims[a], dims[b], dims[ax] + 1), np.int16)
        np.add.at(cross, (u[hit], w[hit], z), np.where(area[hit] > 0, -1, 1))
        wind = np.cumsum(cross, 2, dtype=np.int16)
        vote = np.where(wind[:, :, :-1] > 0, 1, -1) * (wind[:, :, -1:] == 0)
        votes += np.moveaxis(vote, (0, 1, 2), (a, b, ax)).astype(np.int8)
    return votes > 0
