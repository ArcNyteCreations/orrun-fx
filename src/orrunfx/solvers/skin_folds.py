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
NEXT = 0.03  # [m] surfaces this close at rest are layers of one skin
HANDS = 0.78  # at rest the arms stand out from the body: this far out along their reach and on is hand
THIN = 0.035  # [m] parts thinner than this keep their shape
CUFF = 0.03  # the arm reaches this much further into its mitten, so nothing slips in between
ROUNDS = 2
EVEN = 12  # rounds of evening out the direction
FLESH = 2.0e5  # [Pa/m] how hard soft flesh pushes back: about 8 kPa stiff and 4 cm deep
SKIN = (1.0, 50.0)  # density [kg/m2] and stretch stiffness [N/m / that] of the skin over it
SLOPE = 0.35  # how steeply the drawn-back skin rises to the skin around it: a steep dent would catch cloth itself


@wp.kernel
def _look(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), n: wp.array(dtype=wp.vec3), stiff: wp.array(dtype=wp.int32),
          rest: wp.array(dtype=wp.vec3), tris: wp.array(dtype=wp.int32), room: float, deepest: float, out: wp.array(dtype=wp.float32)):  # fmt: skip
    i = wp.tid()
    share = float(0.5)
    q = wp.mesh_query_ray(mesh, x[i] + n[i] * 5.0e-4, n[i], deepest)
    if q.result:  # ty: ignore[missing-attribute]
        if stiff[q.face] == 1:  # ty: ignore[missing-attribute]  # a finger keeps its shape: this side gives all of it
            share = 1.0
        if wp.dot(q.normal, n[i]) < 0.0:  # ty: ignore[missing-attribute]  # another skin, facing this one
            out[i] = wp.max(share * (room - q.t), 0.0)  # ty: ignore[missing-attribute]
        else:  # already inside another part: this ray leaves through its skin
            f = 3 * q.face  # ty: ignore[missing-attribute]
            there = q.u * rest[tris[f]] + q.v * rest[tris[f + 1]] + (1.0 - q.u - q.v) * rest[tris[f + 2]]  # ty: ignore[missing-attribute]
            if (
                wp.length(there - rest[i]) > NEXT
            ):  # (not the next layer of the same skin, such as a waistband over a hip)
                out[i] = share * (room + q.t)  # ty: ignore[missing-attribute]


@wp.kernel
def _through(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), n: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.float32)):
    i = wp.tid()
    t = float(5.0e-4)
    within = int(1)
    for _ in range(12):  # past skins that lie inside this one (what base clothes hide), to where the ray comes out
        q = wp.mesh_query_ray(mesh, x[i] - n[i] * t, -n[i], 1.0)
        if not q.result:  # ty: ignore[missing-attribute]
            break
        t += q.t + 1.0e-4  # ty: ignore[missing-attribute]
        if wp.dot(q.normal, n[i]) < 0.0:  # ty: ignore[missing-attribute]
            out[i] = t
            within -= 1
            if within <= 0:
                break
        else:
            within += 1


@wp.kernel
def _beneath(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), n: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.float32)):
    i = wp.tid()
    q = wp.mesh_query_ray(mesh, x[i] + n[i] * 5.0e-4, n[i], 0.05)
    if q.result and wp.dot(q.normal, n[i]) > 0.0:  # ty: ignore[missing-attribute]
        out[i] = 1.0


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


def _give(
    x: np.ndarray, n: np.ndarray, tris: np.ndarray, room: float, thin: np.ndarray, rest: np.ndarray
) -> np.ndarray:
    """How far each point's skin must give for ``room`` in front of it, both sides sharing it (0: enough room already)."""
    return _cast(
        _look,
        x,
        n,
        tris,
        wp.array(thin[tris].any(1).astype(np.int32), dtype=wp.int32, device="cpu"),
        wp.array(rest.astype(np.float32), dtype=wp.vec3, device="cpu"),
        wp.array(tris.astype(np.int32).ravel(), dtype=wp.int32, device="cpu"),
        room,
        DEEPEST,
    )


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
            cut |= over & np.all(
                [(np.cross(w - v, h - v) * n).sum(1) >= tol for v, w in ((a, b), (b, c), (c, a))], axis=0
            )
    hit[tris[np.concatenate([i[cut], j[cut]])].ravel()] = True
    return hit


def _globe(rings: int = 32, turns: int = 48) -> tuple[np.ndarray, np.ndarray]:
    """Directions all round (N, 3) and the triangles between them, facing out."""
    a = np.pi * np.arange(1, rings) / rings
    b = 2.0 * np.pi * np.arange(turns) / turns
    p = np.stack(
        [np.repeat(np.cos(a), turns), np.outer(np.sin(a), np.cos(b)).ravel(), np.outer(np.sin(a), np.sin(b)).ravel()], 1
    )
    p = np.concatenate([p, [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]])
    i = np.arange((rings - 1) * turns).reshape(rings - 1, turns)
    j = np.roll(i, -1, axis=1)
    top, end = np.full(turns, len(p) - 2), np.full(turns, len(p) - 1)
    t = np.concatenate([np.stack([i[:-1], i[1:], j[1:]], -1).reshape(-1, 3), np.stack([i[:-1], j[1:], j[:-1]], -1).reshape(-1, 3),
                        np.stack([top, i[0], j[0]], 1), np.stack([end, j[-1], i[-1]], 1)])  # fmt: skip
    return p, t


def mittens(frames: np.ndarray, tris: np.ndarray, rest: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The body with each hand in a smooth mitten: ``(frames, triangles, rest)`` with the mittens' points after the skin's.

    Cloth between fingers that close on each other or on a leg has nowhere to go, and coarse cloth can't follow a finger anyway, so
    cloth meets the hull of the hand. A body whose arms don't stand out at ``rest`` (no hands to find) comes back as it was."""
    from scipy.spatial import ConvexHull

    frames, rest, tris = np.asarray(frames), np.asarray(rest, float), np.asarray(tris, int)
    x = rest[:, 0] - np.median(rest[:, 0])
    reach = np.abs(x).max()
    used = np.zeros(len(rest), bool)
    used[tris.ravel()] = True
    way, round_ = _globe()
    more, extra, base = [], [], []
    drop = np.zeros(len(tris), bool)
    n = len(rest)
    for side in (1.0, -1.0):
        ids = np.flatnonzero(used & (side * x > HANDS * reach))
        r = rest[ids]
        if len(ids) < 20 or np.ptp(r[:, 1:], axis=0).max() > 0.5 * reach:  # not the end of an arm
            continue
        mid = r.mean(0)
        _, size, axes = np.linalg.svd(r - mid, full_matrices=False)
        if size[2] < 1e-6:
            continue
        axes = axes * np.array([[1.0], [1.0], [np.sign(np.linalg.det(axes))]])
        d = (way * size) @ axes  # spread along the hand as evenly as round it
        d /= np.linalg.norm(d, axis=1, keepdims=True)

        def glove(p: np.ndarray, r=r, mid=mid, d=d) -> np.ndarray:
            c = p.mean(0)
            u, _, v = np.linalg.svd((r - mid).T @ (p - c))
            u[:, 2] *= np.sign(np.linalg.det(u @ v))
            e = ConvexHull(p).equations
            towards = (d @ (u @ v)) @ e[:, :3].T  # (N, faces)
            t = np.where(towards > 1e-9, -(e[:, :3] @ c + e[:, 3]) / np.maximum(towards, 1e-9), np.inf).min(1)
            return c + (d @ (u @ v)) * t[:, None]

        base.append(glove(r))
        more.append(np.stack([glove(np.asarray(f, float)[ids]) for f in frames]))
        extra.append(round_ + n)
        n += len(way)
        drop |= (side * x[tris] > (HANDS + CUFF) * reach).all(1)
    if not more:
        return frames, tris, rest
    return (
        np.concatenate([frames, *[m.astype(frames.dtype) for m in more]], axis=1),
        np.concatenate([tris[~drop], *extra]),
        np.concatenate([rest, *base]),
    )


def outermost(rest: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """The triangles cloth can meet: without skin that lies just beneath another surface (under base clothes, the lining of the
    mouth). Left in, it would stay put where the surface over it gives way."""
    under = _cast(_beneath, rest, _normals(rest, tris), tris) > 0
    return tris[~under[tris].all(1)]


def room_for(garments) -> float:
    """The room these garments need in a fold: cloth of coarse triangles can't bend into a tight gap."""
    return max([ROOM, *(0.7 * float(g.resolution) for g in garments)])


def parted(
    frames: np.ndarray, tris: np.ndarray, rest: np.ndarray, room: float = ROOM
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``frames`` (K, V, 3) with the skin drawn back wherever it closes on other skin that stood clear of it at ``rest``
    (V, 3), which the cloth was laid around. A frame where nothing closes comes back as it was.

    Also returns the triangles to collide with: right in the crease the skins can't be parted without turning inside out, and
    cloth between them would still be caught, so that little patch, always out of sight, is left open. And the points (V,) that are
    drawn back at some time: there the solver lets the flesh give (``FLESH``), so a bunched sleeve can push for more. Hands come
    back in :func:`mittens`, whose points follow the skin's."""
    from scipy.sparse import coo_matrix

    skin = len(rest)
    frames, tris, rest = mittens(frames, tris, rest)
    tris = outermost(rest, tris)
    thick = _cast(_through, rest, _normals(rest, tris), tris)
    out_x = np.abs(rest[:, 0] - np.median(rest[:, 0]))
    thin = (thick < THIN) | (out_x > HANDS * out_x.max()) | (np.arange(len(rest)) >= skin)
    base = _give(rest, _normals(rest, tris), tris, room, thin, rest)
    base[base > 0.5 * room] = np.inf  # always inside: the lining of the mouth, the backs of the eyes
    base[thin] = np.inf  # hands closing hold no cloth, and drawn in they would turn inside out
    most = np.minimum(0.3 * thick, 0.5 * (room + DEEPEST))
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    near = coo_matrix(
        (np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(rest),) * 2
    ).tocsr()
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
            d = np.maximum(_give(x, n, tris, room, thin, rest) - base, 0.0)
            if d.max() < 5e-4:
                break
            d = np.minimum(eased(np.minimum(d, np.maximum(most - given, 0.0))), np.maximum(most - given, 0.0))
            x -= way * d[:, None]
            given += d
        moved = np.maximum(moved, given)
        if given.any():
            caught = np.maximum(caught, _give(x, _normals(x, tris), tris, room, thin, rest) - base)
    shut = (caught > 0.3 * room).astype(float)
    for _ in range(2):
        shut = np.maximum(shut, near @ shut > 0)
    kept = tris[shut[tris].max(1) == 0]
    soft = moved > 0.1 * room
    soft &= out_x < (HANDS - 2 * CUFF) * out_x.max()  # the wrist lies in its mitten: let go, it would cut through it
    soft &= ~_crossed(out[0], kept, soft)  # skin that already cuts through skin where the run starts can't be let go
    return out.astype(np.asarray(frames).dtype), kept, soft
