"""Room for cloth where a moving body closes on itself.

Lower an arm and the skin of the armpit shuts on whatever is there. Real flesh gives way round a sleeve; a body that moves
as told does not, and cloth caught between two such surfaces has nowhere to go: the solver then takes smaller and smaller
steps and never arrives. :func:`parted` draws both skins back, only where they meet and only as far as the cloth needs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

ROOM = 0.012  # [m] kept between two skins that close on each other: a sleeve and a side, two plies each, and their contact gaps
DEEPEST = 0.05  # [m] skins further into each other than this are left: that is a pose to fix, not a fold
HANDS = 0.78  # at rest the arms stand out from the body: this far out along their reach and on is hand
THIN = 0.035  # [m] parts thinner than this keep their shape
ROUNDS = 2
EVEN = 12  # rounds of evening out the direction
FLESH = 2.0e5  # [Pa/m] how hard soft flesh pushes back: about 8 kPa stiff and 4 cm deep
SKIN = (1.0, 50.0)  # density [kg/m2] and stretch stiffness [N/m / that] of the skin over it
SLOPE = 0.35  # how steeply the drawn-back skin rises to the skin around it: a steep dent would catch cloth itself


@wp.kernel
def _look(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), n: wp.array(dtype=wp.vec3), stiff: wp.array(dtype=wp.int32), room: float,
          deepest: float, out: wp.array(dtype=wp.float32)):  # fmt: skip
    i = wp.tid()
    share = float(0.5)
    q = wp.mesh_query_ray(mesh, x[i] + n[i] * 5.0e-4, n[i], deepest)
    if q.result:  # ty: ignore[missing-attribute]
        if stiff[q.face] == 1:  # ty: ignore[missing-attribute]  # a finger keeps its shape: this side gives all of it
            share = 1.0
        if wp.dot(q.normal, n[i]) < 0.0:  # ty: ignore[missing-attribute]  # another skin, facing this one
            out[i] = wp.max(share * (room - q.t), 0.0)  # ty: ignore[missing-attribute]
        else:  # already inside another part: this ray leaves through its skin
            out[i] = share * (room + q.t)  # ty: ignore[missing-attribute]


@wp.kernel
def _through(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), n: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.float32)):
    i = wp.tid()
    q = wp.mesh_query_ray(mesh, x[i] - n[i] * 5.0e-4, -n[i], 1.0)
    if q.result:  # ty: ignore[missing-attribute]
        out[i] = q.t  # ty: ignore[missing-attribute]


def _normals(x: np.ndarray, tris: np.ndarray) -> np.ndarray:
    fn = np.cross(x[tris[:, 1]] - x[tris[:, 0]], x[tris[:, 2]] - x[tris[:, 0]])
    n = np.stack([np.bincount(tris.ravel(), np.repeat(fn[:, k], 3), len(x)) for k in range(3)], 1)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _cast(kernel, x: np.ndarray, n: np.ndarray, tris: np.ndarray, *how) -> np.ndarray:
    at: Any = wp.array(x.astype(np.float32), dtype=wp.vec3, device="cpu")
    mesh = wp.Mesh(points=at, indices=wp.array(tris.astype(np.int32).ravel(), dtype=wp.int32, device="cpu"))
    out = wp.zeros(len(x), dtype=wp.float32, device="cpu")
    wp.launch(kernel, dim=len(x), device="cpu", outputs=[out],
              inputs=[mesh.id, at, wp.array(n.astype(np.float32), dtype=wp.vec3, device="cpu"), *how])  # fmt: skip
    return out.numpy().astype(float)


def _give(x: np.ndarray, n: np.ndarray, tris: np.ndarray, room: float, thin: np.ndarray) -> np.ndarray:
    """How far each point's skin must give for ``room`` in front of it, both sides sharing it (0: enough room already)."""
    return _cast(_look, x, n, tris, wp.array(thin[tris].any(1).astype(np.int32), dtype=wp.int32, device="cpu"), room, DEEPEST)


def _crossed(x: np.ndarray, tris: np.ndarray, near: np.ndarray) -> np.ndarray:
    """The points of triangles that cut through another triangle, one of the two touching ``near`` (V,)."""
    from scipy.spatial import KDTree

    x = np.asarray(x, np.float32).astype(float)
    mid = x[tris].mean(1)
    size = np.linalg.norm(x[tris] - mid[:, None], axis=2).max(1)
    some = np.flatnonzero(near[tris].any(1))
    hit = np.zeros(len(x), bool)
    if not len(some):
        return hit
    lists = KDTree(mid).query_ball_point(mid[some], size[some] + np.percentile(size, 99.9))
    i, j = np.repeat(some, [len(q) for q in lists]), np.concatenate([np.asarray(q, int) for q in lists])
    ok = ~(tris[i][:, :, None] == tris[j][:, None, :]).any((1, 2))
    i, j = i[ok], j[ok]
    cut = np.zeros(len(i), bool)
    for one, two in ((i, j), (j, i)):
        a, b, c = (x[tris[two, k]] for k in range(3))
        n = np.cross(b - a, c - a)
        for k in range(3):
            p, q = x[tris[one, k]], x[tris[one, (k + 1) % 3]]
            dp, dq = ((p - a) * n).sum(1), ((q - a) * n).sum(1)
            over = dp * dq <= 0
            h = p + (q - p) * (dp / np.where(dp == dq, 1.0, dp - dq))[:, None]
            tol = -1e-3 * (n * n).sum(1)  # as near as touching counts
            cut |= over & np.all([(np.cross(w - v, h - v) * n).sum(1) >= tol for v, w in ((a, b), (b, c), (c, a))], axis=0)
    hit[tris[np.concatenate([i[cut], j[cut]])].ravel()] = True
    return hit


def room_for(garments) -> float:
    """The room these garments need in a fold: cloth of coarse triangles can't bend into a tight gap."""
    return max([ROOM, *(0.7 * float(g.resolution) for g in garments)])


def parted(frames: np.ndarray, tris: np.ndarray, rest: np.ndarray, room: float = ROOM) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``frames`` (K, V, 3) with the skin drawn back wherever it closes on other skin that stood clear of it at ``rest``
    (V, 3), which the cloth was laid around. A frame where nothing closes comes back as it was.

    Also returns the triangles to collide with: right in the crease the skins can't be parted without turning inside out, and
    cloth between them would still be caught, so that little patch, always out of sight, is left open. And the points (V,) that are
    drawn back at some time: there the solver lets the flesh give (``FLESH``), so a bunched sleeve can push for more."""
    from scipy.sparse import coo_matrix

    tris = np.asarray(tris, int)
    thick = _cast(_through, rest, _normals(rest, tris), tris)
    out_x = np.abs(rest[:, 0] - np.median(rest[:, 0]))
    thin = (thick < THIN) | (out_x > HANDS * out_x.max())
    base = _give(rest, _normals(rest, tris), tris, room, thin)
    base[base > 0.5 * room] = np.inf  # always inside: the lining of the mouth, the backs of the eyes
    base[thin] = np.inf  # hands closing hold no cloth, and drawn in they would turn inside out
    most = np.minimum(0.3 * thick, 0.5 * (room + DEEPEST))
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    near = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(rest),) * 2).tocsr()
    near.data[:] = 1.0
    near.sum_duplicates()
    near.data[:] = 1.0
    at, to = np.repeat(np.arange(len(rest)), np.diff(near.indptr)), near.indices
    fall = SLOPE * np.linalg.norm(rest[at] - rest[to], axis=1)
    count = np.maximum(np.diff(near.indptr), 1)[:, None]
    has = np.flatnonzero(np.diff(near.indptr))

    def eased(d: np.ndarray) -> np.ndarray:
        for _ in range(60):
            new = d.copy()
            new[has] = np.maximum(d[has], np.maximum.reduceat(d[to] - fall, near.indptr[has]))
            if np.array_equal(new, d):
                break
            d = new
        return d

    out = np.array(frames, float)
    caught, moved = np.zeros(len(rest)), np.zeros(len(rest))
    for x in out:
        n, given = _normals(x, tris), np.zeros(len(x))
        way = n  # drawn back along the lie of the skin, not of each wrinkle in the crease
        for _ in range(EVEN):
            way = way + near @ way / count
        way = way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-12)
        for _ in range(ROUNDS):
            d = np.maximum(_give(x, n, tris, room, thin) - base, 0.0)
            if d.max() < 5e-4:
                break
            d = np.minimum(eased(np.minimum(d, np.maximum(most - given, 0.0))), np.maximum(most - given, 0.0))
            x -= way * d[:, None]
            given += d
        moved = np.maximum(moved, given)
        if given.any():
            caught = np.maximum(caught, _give(x, _normals(x, tris), tris, room, thin) - base)
    shut = (caught > 0.3 * room).astype(float)
    for _ in range(2):
        shut = np.maximum(shut, near @ shut > 0)
    kept = tris[shut[tris].max(1) == 0]
    soft = moved > 0.1 * room
    soft &= ~_crossed(out[0], kept, soft)  # skin that already cuts through skin where the run starts can't be let go
    return out.astype(np.asarray(frames).dtype), kept, soft
