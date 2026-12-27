"""Room for cloth where a moving body closes on itself.

Lower an arm and the skin of the armpit shuts on whatever is there. Real flesh gives way round a sleeve; a body that moves
as told does not, and cloth caught between two such surfaces has nowhere to go: the solver then takes smaller and smaller
steps and never arrives. :func:`parted` draws both skins back, only where they meet and only as far as the cloth needs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

from ..core.limits import index32

ROOM = 0.012  # [m] kept between two skins that close on each other: a sleeve and a side, two plies each, and their contact gaps
DEEPEST = 0.05  # [m] skins further into each other than this are left: that is a pose to fix, not a fold
NEXT = 0.03  # [m] surfaces this close at rest are layers of one skin
LAYER = 0.015  # [m] separate pieces of skin this close at rest, facing the same way, move together
OWN = 0.15  # [m] skin this near a hand at rest belongs to its arm
PACE = 0.005  # [m] skin gives this much more or less from one frame to the next, at most
FLAKE = 24  # fewer triangles than this on their own are no skin
HANDS = 0.78  # at rest the arms stand out from the body: this far out along their reach and on is hand
WRIST = 0.28  # the wrist is no further from the widest part of the hand than this share of the arms' reach
THIN = 0.035  # [m] parts thinner than this keep their shape
CUFF = 0.03  # the arm reaches this much further into its mitten at most, so nothing slips in between
SUNK = 0.0015  # [m] skin that is deeper in the mitten than this all through the shot is left out
BETWEEN = 20  # places on the way from one frame to the next where crossing skin is looked for
ROUNDS = 2
EVEN = 12  # rounds of evening out the direction
FLESH = 2.0e5  # [Pa/m] how hard soft flesh pushes back: about 8 kPa stiff and 4 cm deep
SKIN = (1.0, 50.0)  # density [kg/m2] and stretch stiffness [N/m / that] of the skin over it
SLOPE = 0.35  # how steeply the drawn-back skin rises to the skin around it: a steep dent would catch cloth itself


@wp.kernel
def _look(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), n: wp.array(dtype=wp.vec3), stiff: wp.array(dtype=wp.int32),
          rest: wp.array(dtype=wp.vec3), ahead: wp.array(dtype=wp.vec3), tris: wp.array(dtype=wp.int32), room: float, deepest: float,
          out: wp.array(dtype=wp.float32)):  # fmt: skip
    i = wp.tid()
    share = float(0.5)
    q = wp.mesh_query_ray(mesh, x[i] + n[i] * 5.0e-4, n[i], deepest)
    if q.result:  # ty: ignore[missing-attribute]
        if stiff[q.face] == 1:  # ty: ignore[missing-attribute]  # a finger keeps its shape: this side gives all of it
            share = 1.0
        f = 3 * q.face  # ty: ignore[missing-attribute]
        there = q.u * rest[tris[f]] + q.v * rest[tris[f + 1]] + (1.0 - q.u - q.v) * rest[tris[f + 2]]  # ty: ignore[missing-attribute]
        apart = wp.length(there - rest[i])
        faced = wp.normalize(wp.cross(rest[tris[f + 1]] - rest[tris[f]], rest[tris[f + 2]] - rest[tris[f]]))
        # One skin a little further on, or its next layer, such as a waistband over a hip: where it wrinkles there is no fold, and
        # drawn back it would only wrinkle more. Nor does skin close that is about as far off as it was at rest.
        one_skin = apart < NEXT and wp.dot(faced, ahead[i]) > -0.5
        if not one_skin and q.t < 0.75 * apart:  # ty: ignore[missing-attribute]
            if wp.dot(q.normal, n[i]) < 0.0:  # ty: ignore[missing-attribute]  # another skin, facing this one
                out[i] = wp.max(share * (room - q.t), 0.0)  # ty: ignore[missing-attribute]
            elif apart > NEXT:  # already inside another part: this ray leaves through its skin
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
    mesh = wp.Mesh(points=at, indices=wp.array(index32(tris).ravel(), dtype=wp.int32, device="cpu"))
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
        wp.array(_normals(rest, tris).astype(np.float32), dtype=wp.vec3, device="cpu"),
        wp.array(index32(tris).ravel(), dtype=wp.int32, device="cpu"),
        room,
        DEEPEST,
    )


@wp.func
def _cuts(p: wp.vec3, q: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3) -> bool:
    """Whether the edge p q goes through the triangle; as near as touching counts."""
    n = wp.cross(b - a, c - a)
    dp, dq = wp.dot(p - a, n), wp.dot(q - a, n)
    if dp * dq > 0.0:
        return False
    h = p
    if dp != dq:
        h = p + (q - p) * (dp / (dp - dq))
    tol = -1.0e-3 * wp.dot(n, n)
    return (
        wp.dot(wp.cross(b - a, h - a), n) >= tol
        and wp.dot(wp.cross(c - b, h - b), n) >= tol
        and wp.dot(wp.cross(a - c, h - c), n) >= tol
    )


@wp.kernel
def _crossing(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), tris: wp.array(dtype=wp.vec3i), some: wp.array(dtype=wp.int32),
              out: wp.array(dtype=wp.int32)):  # fmt: skip
    i = some[wp.tid()]
    t = tris[i]
    m = x[t[0]]  # worked out from here, so that a long way from the origin costs no accuracy
    a, b, c = x[t[0]] - m, x[t[1]] - m, x[t[2]] - m
    room = wp.vec3(1.0e-5)
    query = wp.mesh_query_aabb(mesh, wp.min(a, wp.min(b, c)) + m - room, wp.max(a, wp.max(b, c)) + m + room)
    j = int(0)
    while wp.mesh_query_aabb_next(query, j):
        o = tris[j]
        joined = False
        for k in range(3):
            if o[k] == t[0] or o[k] == t[1] or o[k] == t[2]:
                joined = True
        if joined:
            continue
        d, e, f = x[o[0]] - m, x[o[1]] - m, x[o[2]] - m
        if (_cuts(a, b, d, e, f) or _cuts(b, c, d, e, f) or _cuts(c, a, d, e, f)
                or _cuts(d, e, a, b, c) or _cuts(e, f, a, b, c) or _cuts(f, d, a, b, c)):  # fmt: skip
            out[i] = 1
            out[j] = 1


@wp.kernel
def _folding(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), tris: wp.array(dtype=wp.vec3i), some: wp.array(dtype=wp.int32),
             out: wp.array(dtype=wp.int32)):  # fmt: skip
    i = some[wp.tid()]
    t = tris[i]
    m = x[t[0]]
    a, b, c = x[t[0]] - m, x[t[1]] - m, x[t[2]] - m
    room = wp.vec3(1.0e-5)
    query = wp.mesh_query_aabb(mesh, wp.min(a, wp.min(b, c)) + m - room, wp.max(a, wp.max(b, c)) + m + room)
    j = int(0)
    while wp.mesh_query_aabb_next(query, j):
        o = tris[j]
        if i == j:
            continue
        d, e, f = x[o[0]] - m, x[o[1]] - m, x[o[2]] - m
        for k in range(3):
            p, q = t[k], t[(k + 1) % 3]
            if p != o[0] and p != o[1] and p != o[2] and q != o[0] and q != o[1] and q != o[2] and _cuts(x[p] - m, x[q] - m, d, e, f):
                out[i] = 1
                out[j] = 1
            p, q = o[k], o[(k + 1) % 3]
            if p != t[0] and p != t[1] and p != t[2] and q != t[0] and q != t[1] and q != t[2] and _cuts(x[p] - m, x[q] - m, a, b, c):
                out[i] = 1
                out[j] = 1


def folded_over(x: np.ndarray, tris: np.ndarray, near: np.ndarray) -> np.ndarray:
    """Which triangles (T,) an edge goes through that is not their own, one of the two touching ``near`` (V,): also a triangle folded onto
    the one beside it, which :func:`_crossed` lets pass. The solver starts from no such shape."""
    some = np.flatnonzero(near[tris].any(1))
    if not len(some):
        return np.zeros(len(tris), bool)
    p = wp.array(np.asarray(x, np.float32), dtype=wp.vec3, device="cpu")
    mesh = wp.Mesh(p, wp.array(index32(tris).ravel(), dtype=wp.int32, device="cpu"))  # ty: ignore[invalid-argument-type]
    out = wp.zeros(len(tris), dtype=wp.int32, device="cpu")
    wp.launch(_folding, dim=len(some), inputs=[mesh.id, p, wp.array(index32(tris), dtype=wp.vec3i, device="cpu"),
              wp.array(some.astype(np.int32), dtype=wp.int32, device="cpu"), out], device="cpu")  # fmt: skip
    return out.numpy() > 0


def _crossed(x: np.ndarray, tris: np.ndarray, near: np.ndarray) -> np.ndarray:
    """The points of triangles that cut through another triangle, one of the two touching ``near`` (V,)."""
    some = np.flatnonzero(near[tris].any(1))
    hit = np.zeros(len(x), bool)
    if not len(some):
        return hit
    p = wp.array(np.asarray(x, np.float32), dtype=wp.vec3, device="cpu")
    mesh = wp.Mesh(p, wp.array(index32(tris).ravel(), dtype=wp.int32, device="cpu"))  # ty: ignore[invalid-argument-type]
    out = wp.zeros(len(tris), dtype=wp.int32, device="cpu")
    wp.launch(_crossing, dim=len(some), inputs=[mesh.id, p, wp.array(index32(tris), dtype=wp.vec3i, device="cpu"),
              wp.array(some.astype(np.int32), dtype=wp.int32, device="cpu"), out], device="cpu")  # fmt: skip
    hit[tris[out.numpy() > 0].ravel()] = True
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


def _past_the_wrist(r: np.ndarray, side: float, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """Where the hand starts among the points at the end of an arm: the way along it and a point of the wrist. The wrist is the narrowest
    place shortly before the widest one (the first points are cut off aslant and only look narrow)."""
    mid = r.mean(0)
    way = np.linalg.svd(r - mid, full_matrices=False)[2]
    along = way[0] * (np.sign(way[0, 0]) * side or 1.0)
    s, step = (r - mid) @ along, 0.02 * reach
    starts = np.arange(s.min(), s.max(), step)
    wide = np.full(len(starts), np.nan)
    for i, a in enumerate(starts):
        q = r[(s >= a) & (s < a + step)]
        if len(q) > 4:
            q = q - q.mean(0)
            wide[i] = np.linalg.norm(q - np.outer(q @ along, along), axis=1).max()
    if np.isnan(wide).all():
        return along, mid + float(s.min()) * along
    most = int(np.nanargmax(wide))
    near = np.arange(max(most - round(WRIST / 0.02), 0), most + 1)
    return along, mid + float(starts[near[np.nanargmin(wide[near])]]) * along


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
        if len(ids) < 20:
            continue
        along, wrist = _past_the_wrist(rest[ids], side, reach)
        ids = ids[(rest[ids] - wrist) @ along > 0.0]  # further up the arm, its hull stood off the wrist and no cuff could close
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

        past = (rest - wrist) @ along
        near = np.flatnonzero(used & (side * x > (HANDS - CUFF) * reach) & (past > -CUFF * reach))
        sunk = np.full(len(rest), -np.inf)
        sunk[near] = np.inf

        def glove(p: np.ndarray, skin: np.ndarray, r=r, mid=mid, d=d, near=near, sunk=sunk) -> np.ndarray:
            c = p.mean(0)
            u, _, v = np.linalg.svd((r - mid).T @ (p - c))
            u[:, 2] *= np.sign(np.linalg.det(u @ v))
            e = ConvexHull(p).equations
            sunk[near] = np.minimum(sunk[near], -(skin[near] @ e[:, :3].T + e[:, 3]).max(1))
            towards = (d @ (u @ v)) @ e[:, :3].T  # (N, faces)
            t = np.where(towards > 1e-9, -(e[:, :3] @ c + e[:, 3]) / np.maximum(towards, 1e-9), np.inf).min(1)
            return c + (d @ (u @ v)) * t[:, None]

        base.append(glove(r, rest))
        more.append(np.stack([glove(np.asarray(f, float)[ids], np.asarray(f, float)) for f in frames]))
        extra.append(round_ + n)
        n += len(way)
        # Of the arm in the mitten only the rim stays: a cuff pushed in beside the rest would count as outside the arm, and stay in there.
        drop |= ((side * x[tris] > HANDS * reach) & (past[tris] > CUFF * reach)).all(1) | (sunk[tris] > SUNK).all(1)
    if not more:
        return frames, tris, rest
    return (
        np.concatenate([frames, *[m.astype(frames.dtype) for m in more]], axis=1),
        np.concatenate([tris[~drop], *extra]),
        np.concatenate([rest, *base]),
    )


@wp.kernel
def _near(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), n: wp.array(dtype=wp.vec3), reach: float, out: wp.array(dtype=wp.float32)):  # fmt: skip
    i = wp.tid()
    out[i] = reach
    q = wp.mesh_query_point_sign_normal(mesh, x[i], reach)
    if q.result:  # ty: ignore[missing-attribute]
        out[i] = q.sign * wp.length(x[i] - wp.mesh_eval_position(mesh, q.face, q.u, q.v))  # ty: ignore[missing-attribute]


def layers(rest: np.ndarray, tris: np.ndarray, reach: float) -> np.ndarray:
    """Pairs (P, 2) of points within ``reach`` that lie on separate pieces of skin facing the same way: a hem on the skin under it."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import KDTree

    a, b = np.r_[tris[:, 0], tris[:, 1]], np.r_[tris[:, 1], tris[:, 2]]
    piece = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(rest),) * 2), directed=False)[1]
    used, n = np.unique(tris), _normals(rest, tris)
    e = used[KDTree(rest[used]).query_pairs(reach, output_type="ndarray")]
    return e[(piece[e[:, 0]] != piece[e[:, 1]]) & ((n[e[:, 0]] * n[e[:, 1]]).sum(1) > 0.5)]


def outermost(rest: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """The triangles cloth can meet: without skin that lies just beneath another surface (under base clothes, the lining of the
    mouth). Left in, it would stay put where the surface over it gives way."""
    under = _cast(_beneath, rest, _normals(rest, tris), tris) > 0
    return tris[~under[tris].all(1)]


def _steady(gave: np.ndarray) -> np.ndarray:
    """How far the skin gives in each frame (K, V), without what shows in one frame only, and coming and going no faster than ``PACE``."""
    if len(gave) > 2:
        gave = np.concatenate([gave[:1], np.median([gave[:-2], gave[1:-1], gave[2:]], axis=0), gave[-1:]])
        gave[-1] = np.minimum(gave[-1], gave[-2] + PACE)
    gave = gave.copy()
    for k in range(1, len(gave)):
        gave[k] = np.maximum(gave[k], gave[k - 1] - PACE)
    for k in range(len(gave) - 2, 0, -1):  # the first frame is where the cloth lies already
        gave[k] = np.maximum(gave[k], gave[k + 1] - PACE)
    return gave


def _whole(tris: np.ndarray, n: int) -> np.ndarray:
    """Without the loose flakes that leaving triangles out has cut off: a flake covers nothing and catches cloth."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    a, b = np.r_[tris[:, 0], tris[:, 1]], np.r_[tris[:, 1], tris[:, 2]]
    piece = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)[1]
    of = piece[tris[:, 0]] if len(tris) else np.zeros(0, int)
    return tris[np.bincount(of, minlength=1)[of] >= FLAKE]


def _hands(tris: np.ndarray, skin: int) -> list[np.ndarray]:
    """The triangles of each mitten (:func:`mittens` adds them after the ``skin``'s points, one hand after the other)."""
    n, t = len(_globe()[0]), tris[(tris >= skin).all(1)]
    return [t[(t[:, 0] - skin) // n == k] for k in range(2)]


def room_for(garments) -> float:
    """The room these garments need in a fold: cloth of coarse triangles can't bend into a tight gap."""
    return max([ROOM, *(0.7 * float(g.resolution) for g in garments)])


def _neighbours(n: int, tris: np.ndarray, over: np.ndarray):
    """Which points are joined by an edge, or lie on each other (:func:`layers`), as a matrix of ones."""
    from scipy.sparse import coo_matrix

    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]], over])
    near = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    near.sum_duplicates()
    near.data[:] = 1.0
    return near


def easing(rest: np.ndarray, tris: np.ndarray, over: np.ndarray):
    """A function that spreads how far each point gives over the skin around it, falling off by ``SLOPE``: no steps."""
    near = _neighbours(len(rest), tris, over)
    at, to = np.repeat(np.arange(len(rest)), np.diff(near.indptr)), near.indices
    fall = SLOPE * np.linalg.norm(rest[at] - rest[to], axis=1)
    has = np.flatnonzero(np.diff(near.indptr))

    def eased(d: np.ndarray) -> np.ndarray:
        for _ in range(60):
            new = d.copy()
            new[has] = np.maximum(d[has], np.maximum.reduceat(d[to] - fall, near.indptr[has]))
            if np.array_equal(new, d):
                break
            d = new
        return d

    return eased


def parted(
    frames: np.ndarray, tris: np.ndarray, rest: np.ndarray, room: float = ROOM
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``frames`` (K, V, 3) with the skin drawn back wherever it closes on other skin that stood clear of it at ``rest``
    (V, 3), which the cloth was laid around. A frame where nothing closes comes back as it was.

    Also returns the triangles to collide with: right in the crease the skins can't be parted without turning inside out, and
    cloth between them would still be caught, so that little patch, always out of sight, is left open. And the points (V,) that are
    drawn back at some time: there the solver lets the flesh give (``FLESH``), so a bunched sleeve can push for more. Hands come
    back in :func:`mittens`, whose points follow the skin's."""
    skin = len(rest)
    frames, tris, rest = mittens(frames, tris, rest)
    tris = outermost(rest, tris)
    thick = _cast(_through, rest, _normals(rest, tris), tris)
    over = layers(rest, tris, LAYER)  # what lies on a thing is as thick as the thing, and goes where it goes
    for a, b in (over.T, over[:, ::-1].T):
        np.maximum.at(thick, a, thick[b].copy())
    out_x = np.abs(rest[:, 0] - np.median(rest[:, 0]))
    thin = (thick < THIN) | (out_x > HANDS * out_x.max()) | (np.arange(len(rest)) >= skin)
    base = _give(rest, _normals(rest, tris), tris, room, thin, rest)
    base[base > 0.5 * room] = np.inf  # always inside: the lining of the mouth, the backs of the eyes
    base[thin] = np.inf  # hands closing hold no cloth, and drawn in they would turn inside out
    most = np.minimum(0.3 * thick, 0.5 * (room + DEEPEST))
    near = _neighbours(len(rest), tris, over)
    count = np.maximum(np.diff(near.indptr), 1)[:, None]
    eased = easing(rest, tris, over)
    hands = [t for t in _hands(tris, skin) if len(t)]
    n0 = _normals(rest, tris)
    # what each hand may come to rest on: not its own arm, which reaches into it
    meets = [~thin & (_cast(_near, rest, n0, t, OWN) > 0.99 * OWN) for t in hands]

    def wanted(x: np.ndarray, n: np.ndarray) -> np.ndarray:
        d = np.maximum(_give(x, n, tris, room, thin, rest) - base, 0.0)
        for t, on in zip(hands, meets, strict=True):  # a hand comes from any side, and it won't give
            d = np.where(on, np.maximum(d, room - _cast(_near, x, n, t, room)), d)
        return d

    out = np.array(frames, float)
    ways, gave = np.zeros(out.shape, np.float32), np.zeros(out.shape[:2], np.float32)
    for k, x in enumerate(out.copy()):
        n, given = _normals(x, tris), np.zeros(len(x))
        way = n  # drawn back along the lie of the skin, not of each wrinkle in the crease
        for _ in range(EVEN):
            way = way + near @ way / count
        way = way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-12)
        for _ in range(ROUNDS):
            d = wanted(x, n)
            if d.max() < 5e-4:
                break
            d = np.minimum(eased(np.minimum(d, np.maximum(most - given, 0.0))), np.maximum(most - given, 0.0))
            x -= way * d[:, None]
            given += d
        ways[k], gave[k] = way, given
    gave = _steady(gave)
    out -= ways * gave[:, :, None]
    caught, moved = np.zeros(len(rest)), gave.max(0)
    for x, g in zip(out, gave, strict=True):
        if g.any():
            caught = np.maximum(caught, wanted(x, _normals(x, tris)))
    shut = (caught > 0.3 * room).astype(float)
    for _ in range(2):
        shut = np.maximum(shut, near @ shut > 0)
    kept = _whole(tris[shut[tris].max(1) == 0], len(rest))
    soft = moved > 0.1 * room
    soft &= out_x < (HANDS - 2 * CUFF) * out_x.max()  # the wrist lies in its mitten: let go, it would cut through it
    # Skin that cuts through skin somewhere on the way can't be let go: the solver lets held skins cross, but not one that gives.
    held = _crossed(out[0], kept, soft)
    for x, y in zip(out[:-1], out[1:], strict=True):
        if soft.any() and np.abs(y - x).max() > 1e-5:
            for u in range(1, BETWEEN + 1):
                held |= _crossed(x + (y - x) * (u / BETWEEN), kept, soft & ~held)
    for _ in range(2):  # and the skin right beside it
        held = held | (near @ held.astype(float) > 0)
    soft &= ~held
    return out.astype(np.asarray(frames).dtype), kept, soft
