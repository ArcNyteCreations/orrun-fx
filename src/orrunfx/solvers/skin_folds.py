"""Room for cloth where a moving body closes on itself.

Lower an arm and the skin of the armpit shuts on whatever is there. Real flesh gives way round a sleeve; a body that moves
as told does not, and cloth caught between two such surfaces has nowhere to go: the solver then takes smaller and smaller
steps and never arrives. :func:`parted` draws both skins back, only where they meet and only as far as the cloth needs.
"""

from __future__ import annotations

import numpy as np
import warp as wp

ROOM = 0.012  # [m] kept between two skins that close on each other: a sleeve and a side, two plies each, and their contact gaps
DEEPEST = 0.05  # [m] skins further into each other than this are left: that is a pose to fix, not a fold
THIN = 0.03  # [m] parts thinner than this keep their shape
ROUNDS = 2
SPREAD = 12  # rounds of smoothing over neighbouring points, so the drawn-back skin has no edge


@wp.kernel
def _look(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), n: wp.array(dtype=wp.vec3), room: float, deepest: float,
          out: wp.array(dtype=wp.float32)):  # fmt: skip
    i = wp.tid()
    q = wp.mesh_query_ray(mesh, x[i] + n[i] * 5.0e-4, n[i], deepest)
    if q.result:  # ty: ignore[missing-attribute]
        if wp.dot(q.normal, n[i]) < 0.0:  # ty: ignore[missing-attribute]  # another skin, facing this one
            out[i] = wp.max(0.5 * (room - q.t), 0.0)  # ty: ignore[missing-attribute]
        else:  # already inside another part: this ray leaves through its skin
            out[i] = 0.5 * (room + q.t)  # ty: ignore[missing-attribute]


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


def _cast(kernel, x: np.ndarray, n: np.ndarray, tris: np.ndarray, *how: float) -> np.ndarray:
    at = wp.array(x.astype(np.float32), dtype=wp.vec3, device="cpu")
    mesh = wp.Mesh(points=at, indices=wp.array(tris.astype(np.int32).ravel(), dtype=wp.int32, device="cpu"))
    out = wp.zeros(len(x), dtype=wp.float32, device="cpu")
    wp.launch(kernel, dim=len(x), device="cpu", outputs=[out],
              inputs=[mesh.id, at, wp.array(n.astype(np.float32), dtype=wp.vec3, device="cpu"), *how])  # fmt: skip
    return out.numpy().astype(float)


def _give(x: np.ndarray, n: np.ndarray, tris: np.ndarray, room: float) -> np.ndarray:
    """How far each point's skin must give for ``room`` in front of it, both sides sharing it (0: enough room already)."""
    return _cast(_look, x, n, tris, room, DEEPEST)


def room_for(garments) -> float:
    """The room these garments need in a fold: cloth of coarse triangles can't bend into a tight gap."""
    return max([ROOM, *(0.7 * float(g.resolution) for g in garments)])


def parted(frames: np.ndarray, tris: np.ndarray, rest: np.ndarray, room: float = ROOM) -> np.ndarray:
    """``frames`` (K, V, 3) with the skin drawn back wherever it closes on other skin that stood clear of it at ``rest``
    (V, 3), which the cloth was laid around. A frame where nothing closes comes back as it was."""
    from scipy.sparse import coo_matrix, diags

    tris = np.asarray(tris, int)
    base = _give(rest, _normals(rest, tris), tris, room)
    base[base > 0.5 * room] = np.inf  # always inside: the lining of the mouth, the backs of the eyes
    thick = _cast(_through, rest, _normals(rest, tris), tris)
    base[thick < THIN] = np.inf  # fingers closing on each other hold no cloth, and drawn in they would turn inside out
    most = np.minimum(0.3 * thick, 0.5 * (room + DEEPEST))
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    near = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(rest),) * 2).tocsr()
    near.data[:] = 1.0
    mean = diags(1.0 / np.maximum(np.asarray(near.sum(1)).ravel(), 1.0)) @ near
    out = np.array(frames, float)
    for x in out:
        n, given = _normals(x, tris), np.zeros(len(x))
        for _ in range(ROUNDS):
            d = np.maximum(_give(x, n, tris, room) - base, 0.0)
            if d.max() < 5e-4:
                break
            for _ in range(SPREAD):
                d = np.maximum(d, mean @ d)
            d = np.minimum(d, np.maximum(most - given, 0.0))
            x -= n * d[:, None]
            given += d
    return out.astype(np.asarray(frames).dtype)
