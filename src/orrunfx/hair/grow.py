# SPDX-License-Identifier: GPL-3.0-or-later
"""Grow fibres: scatter follicles on the skin, follow the groom field, keep out of the body, then
clump, curl and frizz.

Everything is vectorised over fibres (one numpy step per point along them), deterministic for a seed,
and float32 in the result, so 100k fibres of 16 points take seconds and tens of megabytes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .field import GroomField, _unit
from .kinds import Kind
from .strands import Strands

SKIN_GAP = 0.3e-3  # m: fibres keep at least this (plus their radius) off the skin


def hash01(ids: np.ndarray, salt: int) -> np.ndarray:
    """A float in [0, 1) per id, the same on every machine (splitmix64)."""
    with np.errstate(over="ignore"):
        z = np.asarray(ids, np.uint64) + np.uint64(salt) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) / float(2**53)


@dataclass
class Roots:
    positions: np.ndarray  # (S, 3)
    normals: np.ndarray  # (S, 3)
    tri: np.ndarray  # (S, 3) skin points of the follicle's triangle
    uvw: np.ndarray  # (S, 3) barycentric
    ids: np.ndarray  # (S,)
    scale: np.ndarray  # (S,) length multiplier (from a "length" map), 1 by default

    def __len__(self) -> int:
        return len(self.ids)


def _thin_evenly(pos: np.ndarray, keep: int) -> np.ndarray:
    """Indices of ``keep`` of the candidate points, removing the most crowded one at a time (sample
    elimination): what is left is evenly spaced, like scales in rows or feathers in tracts."""
    import heapq

    from scipy.spatial import cKDTree

    n = len(pos)
    if keep >= n:
        return np.arange(n)
    tree = cKDTree(pos)
    k = min(9, n)
    dist, nb = tree.query(pos, k, workers=1)
    alive = np.ones(n, bool)
    near = dist[:, 1].copy()
    heap = list(zip(near.tolist(), range(n), strict=True))
    heapq.heapify(heap)
    users: list[list[int]] = [[] for _ in range(n)]  # who lists i as a neighbour
    for i in range(n):
        for j in nb[i, 1:]:
            users[j].append(i)
    left = n
    while left > keep and heap:
        d, i = heapq.heappop(heap)
        if not alive[i] or d != near[i]:
            continue
        alive[i] = False
        left -= 1
        for u in users[i]:  # their nearest neighbour may have been i: find the nearest still alive
            if not alive[u]:
                continue
            cand = [(dist[u, m], nb[u, m]) for m in range(1, k) if alive[nb[u, m]]]
            nd = min(cand)[0] if cand else float(tree.query(pos[u], k=min(n, 64), workers=1)[0][-1])
            if nd != near[u]:
                near[u] = nd
                heapq.heappush(heap, (nd, u))
    return np.flatnonzero(alive)


def scatter_roots(points, tris, count: int, seed: int = 0, density=None, length=None, normals=None,
                  even: bool = False) -> Roots:
    """``count`` follicles spread over the triangles by area times density. ``density`` and ``length``
    are optional per-point maps (0..1 and a length multiplier); ``normals`` per-point skin normals. ``even``
    spaces them evenly (four times as many random candidates, thinned to ``count``) instead of at random."""
    p = np.asarray(points, np.float64)
    tris = np.asarray(tris, np.int64)
    a, b, c = p[tris[:, 0]], p[tris[:, 1]], p[tris[:, 2]]
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1) / 2
    weight = area * (np.asarray(density, np.float64)[tris].mean(1) if density is not None else 1.0)
    weight = np.maximum(weight, 0.0)
    if count <= 0 or weight.sum() <= 0:
        z = np.zeros((0, 3))
        return Roots(z, z, np.zeros((0, 3), np.int64), z, np.zeros(0, np.int64), np.zeros(0))
    rng = np.random.Generator(np.random.PCG64(seed))
    draw = count * 4 if even else count
    face = rng.choice(len(tris), size=draw, p=weight / weight.sum())
    r1, r2 = rng.random(draw), rng.random(draw)
    s = np.sqrt(r1)
    w = np.stack([1 - s, s * (1 - r2), s * r2], 1)
    pos = np.einsum("nk,nkd->nd", w, p[tris[face]])
    if even:
        kept = _thin_evenly(pos, count)
        face, w, pos = face[kept], w[kept], pos[kept]
    if normals is None:
        from .field import vertex_normals
        normals = vertex_normals(p, tris)
    nrm = _unit(np.einsum("nk,nkd->nd", w, np.asarray(normals, np.float64)[tris[face]]))
    scale = np.einsum("nk,nk->n", w, np.asarray(length, np.float64)[tris[face]]) if length is not None else \
        np.ones(count)
    return Roots(pos, nrm, tris[face], w, np.arange(count, dtype=np.int64), scale)


def push_out(x: np.ndarray, surface, gap) -> tuple[np.ndarray, tuple]:
    """Move points that are closer than ``gap`` to the skin (or inside) out along the skin normal.
    Returns the moved points and their (distance, normal, closest point) query, updated for the move."""
    d, n, c = surface.query(x)
    gap = np.broadcast_to(np.asarray(gap, np.float64), d.shape)
    deficit = np.maximum(gap - d, 0.0)
    if np.any(deficit > 0):
        x = x + deficit[:, None] * n
        d = d + deficit
        for _ in range(3):  # curved or inexact surfaces: check the moved points again
            bad = np.nonzero(deficit > 1e-7)[0]
            if not len(bad):
                break
            db, nb, cb = surface.query(x[bad])
            deficit = np.zeros_like(d)
            deficit[bad] = np.maximum(gap[bad] - db, 0.0)
            x[bad] += deficit[bad, None] * nb
            d[bad], n[bad], c[bad] = db + deficit[bad], nb, cb
    return x, (d, n, c)


def _frames(P: np.ndarray, up: np.ndarray):
    """Tangent T and two normals (B1, B2) along fibres P (S, n, 3), B1 starting near ``up`` (S, 3) and
    carried along by parallel transport (so curls do not twist)."""
    T = np.zeros_like(P)
    T[:, :-1] = P[:, 1:] - P[:, :-1]
    T[:, -1] = T[:, -2]
    T = _unit(T)
    B1 = np.zeros_like(P)
    b = up - np.einsum("sd,sd->s", up, T[:, 0])[:, None] * T[:, 0]
    bad = np.linalg.norm(b, axis=1) < 1e-6
    if np.any(bad):
        alt = np.where(np.abs(T[bad, 0, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
        b[bad] = np.cross(T[bad, 0], alt)
    B1[:, 0] = _unit(b)
    for i in range(1, P.shape[1]):
        b = B1[:, i - 1] - np.einsum("sd,sd->s", B1[:, i - 1], T[:, i])[:, None] * T[:, i]
        B1[:, i] = _unit(b)
    return T, B1, np.cross(T, B1)


def grow_paths(
    roots: Roots,
    field: GroomField,
    kind: Kind,
    length: float | None = None,
    segments: int | None = None,
    length_jitter: float = 0.1,
    lift: float | None = None,
    volume: float | None = None,
    seed: int = 0,
    root_lift=None,
    root_volume=None,
    only=None,
    base=None,
) -> np.ndarray:
    """Points (S, segments + 1, 3) of fibres grown from ``roots`` along ``field``, before clumps, curl and frizz.

    Each fibre grows on its own, so a brush stroke only needs the fibres it reaches regrown: pass ``only``
    (a mask or indices) and ``base`` (the previous paths) to grow just those and keep the rest.
    """
    S = len(roots)
    nseg = int(segments or kind.segments)
    npts = nseg + 1
    L = float(length if length is not None and length > 0 else kind.length)
    lift = kind.lift if lift is None else lift
    volume = kind.volume if volume is None else volume
    if root_lift is not None:
        lift = np.asarray(root_lift, np.float64)
    if root_volume is not None:
        volume = np.asarray(root_volume, np.float64)
    idx = np.arange(S) if only is None else np.flatnonzero(only) if np.asarray(only).dtype == bool \
        else np.asarray(only, np.int64)
    if base is not None and only is not None:
        if base.shape != (S, npts, 3):
            raise ValueError(f"base paths have shape {base.shape}, expected {(S, npts, 3)}")
        P = base.copy()
    else:
        P = np.zeros((S, npts, 3))
        idx = np.arange(S)
    if not len(idx):
        return P
    if np.ndim(lift):
        lift = lift[idx]
    if np.ndim(volume):
        volume = volume[idx]
    ids = roots.ids[idx]
    lengths = L * roots.scale[idx] * (1.0 + length_jitter * (2.0 * hash01(ids, seed * 7 + 1) - 1.0))
    step = (lengths / nseg)[:, None]
    u = np.linspace(0.0, 1.0, npts)
    gap = SKIN_GAP + kind.radius_at(u)
    from .grow_wp import grow_paths_warp, wanted

    device = wanted(field.surface)
    if device is not None:  # one GPU thread per fibre (H3b)
        P[idx] = grow_paths_warp(device, roots.positions[idx], step.ravel(), lift, volume, gap, field,
                                 kind.straight)
        return P
    x = roots.positions[idx].copy()
    Q = np.zeros((len(idx), npts, 3))
    Q[:, 0] = x
    q = None
    root_dir = None
    for i in range(1, npts):
        if kind.straight and root_dir is not None:
            dirn = root_dir
        else:
            k1 = field.direction(x, lift=lift, volume=volume, query=q)
            mid, qm = push_out(x + 0.5 * step * k1, field.surface, gap[i - 1])
            dirn = field.direction(mid, lift=lift, volume=volume, query=qm)  # midpoint (RK2)
            if root_dir is None:
                root_dir = dirn
        x = x + step * dirn
        x, q = push_out(x, field.surface, gap[i])
        Q[:, i] = x
    P[idx] = Q
    return P


def finish(
    P: np.ndarray,
    roots: Roots,
    field: GroomField,
    kind: Kind,
    clump_size: int = 0,
    clump: float = 0.0,
    clump_profile: float = 1.5,
    curl_radius: float = 0.0,
    curl_turns: float = 0.0,
    frizz: float = 0.0,
    seed: int = 0,
    skin_n: np.ndarray | None = None,
) -> Strands:
    """Grown paths (from grow_paths) with clumps, curl and frizz added, as Strands. skin_n: the skin normal
    under each path point, when the caller already has it (used only if no modifier moved the points)."""
    S, npts = P.shape[:2]
    nseg = npts - 1
    u = np.linspace(0.0, 1.0, npts)
    gap = SKIN_GAP + kind.radius_at(u)
    if S == 0:
        return _pack(P, roots, kind, u, np.zeros((0, npts, 3)), seed, {})
    ids = roots.ids
    prim_extra: dict[str, np.ndarray] = {}
    clump = np.asarray(clump, np.float64)  # one value, or one per fibre (a clump brush)
    if clump_size > 1 and (clump > 0).any():
        nlead = max(1, S // int(clump_size))
        lead = np.sort(np.argsort(hash01(ids, seed * 7 + 2))[:nlead])
        _, which = cKDTree(roots.positions[lead]).query(roots.positions, k=1, workers=-1)
        leader = lead[which]
        w = (clump.reshape(-1, 1) * u[None, :] ** clump_profile)[..., None]
        P = P + w * (P[leader] - P)
        prim_extra["clump"] = leader.astype(np.int64)
    if (curl_radius > 0 and curl_turns > 0) or frizz > 0:
        _T, B1, B2 = _frames(P, roots.normals)
        ramp = np.clip(u / 0.15, 0.0, 1.0)[None, :]  # no curl right at the root
        if curl_radius > 0 and curl_turns > 0:
            phase = 2 * np.pi * hash01(ids, seed * 7 + 3)[:, None] + 2 * np.pi * curl_turns * u[None, :]
            off = curl_radius * ramp
            P = P + off[..., None] * (np.cos(phase)[..., None] * B1 + np.sin(phase)[..., None] * B2) \
                - (off * np.cos(phase[:, :1]))[..., None] * B1[:, :1]  # keep the root on the skin
        if frizz > 0:
            for k, B in enumerate((B1, B2)):
                r = 2.0 * hash01(ids[:, None] * npts + np.arange(npts)[None], seed * 7 + 4 + k) - 1.0
                P = P + (frizz * u[None, :] ** 1.5 * r)[..., None] * B
    moved = bool(prim_extra) or curl_radius > 0 or frizz > 0
    from .grow_wp import push_points, wanted

    device = wanted(field.surface)
    if moved and device is not None:  # push out and find the skin normals on the GPU
        g = np.tile(np.concatenate([[-np.inf], gap[1:]]), S)  # roots stay where they are
        flat, nrm = push_points(device, field.surface, P.reshape(-1, 3), g)
        P, skin_n = flat.reshape(S, npts, 3), nrm.reshape(S, npts, 3)
    elif moved:  # modifiers can pull points into the body
        P = P.copy()
        flat = P[:, 1:].reshape(-1, 3)
        flat, _ = push_out(flat, field.surface, np.tile(gap[1:], S))
        P[:, 1:] = flat.reshape(S, nseg, 3)
    if skin_n is None or (moved and device is None):
        skin_n = field.surface.query(P.reshape(-1, 3))[1].reshape(S, npts, 3)
    return _pack(P, roots, kind, u, skin_n, seed, prim_extra)


def grow(
    roots: Roots,
    field: GroomField,
    kind: Kind,
    length: float | None = None,
    segments: int | None = None,
    length_jitter: float = 0.1,
    lift: float | None = None,
    volume: float | None = None,
    clump_size: int = 0,
    clump: float = 0.0,
    clump_profile: float = 1.5,
    curl_radius: float = 0.0,
    curl_turns: float = 0.0,
    frizz: float = 0.0,
    seed: int = 0,
    root_lift=None,
    root_volume=None,
) -> Strands:
    """Fibres grown from ``roots`` through ``field``.

    clump_size: fibres per clump (0 = no clumps); clump: 0..1 (or one per fibre) how tightly they gather toward their clump's
    leader, rising from root to tip by ``clump_profile``; curl_radius/turns: a helix around each fibre;
    frizz: random wiggle (m) growing toward the tip. root_lift / root_volume: per-fibre values (degrees, m)
    that replace lift and volume (a puff brush).
    """
    P = grow_paths(roots, field, kind, length, segments, length_jitter, lift, volume, seed, root_lift, root_volume)
    return finish(P, roots, field, kind, clump_size, clump, clump_profile, curl_radius, curl_turns, frizz, seed)


SQUARE = 0.1  # below this |skin normal across the fibre| the fibre stands square off the skin


def _transport(n: np.ndarray, t0: np.ndarray, t1: np.ndarray) -> np.ndarray:
    """Vectors n (square to tangents t0) turned by the smallest rotation taking t0 to t1 (parallel transport,
    whole even through a sharp bend)."""
    a = np.cross(t0, t1)
    c = np.einsum("sd,sd->s", t0, t1)[:, None]
    k = 1.0 / np.maximum(1.0 + c, 1e-9)
    out = n * c + np.cross(a, n) + a * np.einsum("sd,sd->s", a, n)[:, None] * k
    back = c[:, 0] < -0.999999  # turned right back: any half turn about n keeps it
    out[back] = n[back]
    return out - np.einsum("sd,sd->s", out, t1)[:, None] * t1


def _ribbon_normals(T: np.ndarray, skin_n: np.ndarray) -> np.ndarray:
    """Each point's ribbon normal: the skin normal made square to the fibre, so a ribbon faces off the skin.
    Where the fibre stands square off the skin (a raised feather, a quill) that projection shrinks to nothing and
    its direction is noise, so the normal carried from the point before takes over smoothly; elsewhere it is
    the plain projection, unchanged."""
    n = T.shape[1]
    proj = skin_n - np.einsum("snd,snd->sn", skin_n, T)[..., None] * T
    L = np.linalg.norm(proj, axis=2)
    if not (L < SQUARE).any():
        return _unit(proj)
    N = np.zeros_like(T)
    b = proj[:, 0]
    bad = L[:, 0] < 1e-6
    if bad.any():  # a root square off the skin: any normal square to the fibre
        t0 = T[bad, 0]
        alt = np.where(np.abs(t0[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
        b[bad] = np.cross(t0, alt)
    N[:, 0] = _unit(b)
    for i in range(1, n):
        c = _transport(N[:, i - 1], T[:, i - 1], T[:, i])
        w = np.clip(1.0 - L[:, i] / SQUARE, 0.0, 1.0)[:, None]
        N[:, i] = _unit(proj[:, i] + w * SQUARE * _unit(c))
    return N


def _pack(P, roots, kind, u, skin_n, seed, prim_extra) -> Strands:
    S, npts = P.shape[:2]
    if S:
        T = np.zeros_like(P)
        T[:, :-1] = P[:, 1:] - P[:, :-1]
        T[:, -1] = T[:, -2]
        T = _unit(T)
        N = _ribbon_normals(T, skin_n)
    else:
        N = np.zeros_like(P)
    width = np.tile(kind.radius_at(u), S)
    return Strands(
        points=P.reshape(-1, 3).astype(np.float32),
        counts=np.full(S, npts, np.int32),
        width=width.astype(np.float32),
        normal=N.reshape(-1, 3).astype(np.float32),
        kind=np.full(S, kind.name, dtype=object),
        root_tri=roots.tri.astype(np.int64),
        root_uvw=roots.uvw.astype(np.float32),
        ids=roots.ids.astype(np.int64),
        prim_extra=prim_extra,
    )
