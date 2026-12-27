# SPDX-License-Identifier: GPL-3.0-or-later
"""Metal plates as solid meshes: the shapes ``armory.py`` builds armor from (docs/plans/plate-armor.md).

A plate starts as a grid of points (its middle surface) and a number at each saying whether it is inside the outline. It is
cut exactly along that outline, given its thickness, and its edges are rounded, rolled over a wire or roped. Rivets, straps,
spikes and horns are small solids beside it."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

METAL, TRIM, RIVET, STRAP, LINING = range(5)  # what a triangle is made of
EDGES = ("plain", "rolled", "roped")


@dataclass
class Solid:
    points: np.ndarray  # (n, 3)
    tris: np.ndarray  # (t, 3) outside facing out
    parts: np.ndarray  # (t,) METAL...
    skin: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # points of the middle surface
    normal: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # and which way is out there
    deep: np.ndarray = field(default_factory=lambda: np.zeros(0))  # and how far it is to an edge one can look under
    faces: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), int))  # and its triangles

    def moved(self, m: np.ndarray) -> Solid:
        r, t = m[:3, :3], m[:3, 3]
        flip = np.linalg.det(r) < 0
        return Solid(self.points @ r.T + t, self.tris[:, ::-1] if flip else self.tris, self.parts, self.skin @ r.T + t,
                     self.normal @ np.linalg.inv(r) if len(self.normal) else self.normal, self.deep,
                     self.faces[:, ::-1] if flip else self.faces)  # fmt: skip


def join(solids: list[Solid]) -> Solid:
    """Several as one. Small parts (rivets, straps) have no middle surface and add none."""
    n = np.cumsum([0, *(len(s.points) for s in solids)])
    m = np.cumsum([0, *(len(s.skin) for s in solids)])
    return Solid(np.concatenate([s.points for s in solids]), np.concatenate([s.tris + k for s, k in zip(solids, n, strict=False)]),
                 np.concatenate([s.parts for s in solids]), np.concatenate([s.skin for s in solids]),
                 np.concatenate([s.normal for s in solids]), np.concatenate([s.deep for s in solids]),
                 np.concatenate([s.faces + k for s, k in zip(solids, m, strict=False)]))  # fmt: skip


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def normals(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    fn = np.repeat(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), 3, axis=0)
    i = t.ravel()
    return unit(np.stack([np.bincount(i, fn[:, k], minlength=len(p)) for k in range(3)], 1))


# -- cutting --------------------------------------------------------------------------------------------------------
def clip(v: np.ndarray, t: np.ndarray, f: np.ndarray, snap: float = 0.25) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The part of a mesh where ``f`` (a number at each point) is 0 or more, cut straight along f = 0. ``v`` may carry
    more columns than x, y, z; they are carried along. Points close to the cut are moved onto it, so no slivers are left."""
    v, f = np.array(v, float), np.array(f, float)
    if (f >= 0).all():
        return v, t, f
    e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0)
    a, b = e[(f[e[:, 0]] > 0) & (f[e[:, 1]] < 0) | (f[e[:, 0]] < 0) & (f[e[:, 1]] > 0)].T
    if len(a):
        s = f[a] / (f[a] - f[b])
        who, to, at = np.concatenate([a, b]), np.concatenate([b, a]), np.concatenate([s, 1.0 - s])
        near = at < snap
        who, to, at = who[near], to[near], at[near]
        order = np.argsort(at)[::-1]  # the nearest cut is written last
        new = v[who] + at[:, None] * (v[to] - v[who])
        v[who[order]], f[who[order]] = new[order], 0.0
    ins = f >= 0
    k = ins[t].sum(1)
    out = [t[(k == 3) & (f[t] > 0).any(1)]]
    extra: list[np.ndarray] = []
    made: dict = {"n": len(v)}

    def cross(i, o):  # where the edge from an inside point to an outside one is cut (the point itself when it lies on the cut)
        on = f[i] == 0
        key, inv = np.unique(i.astype(np.int64) * len(v) + o, return_inverse=True)
        got = made["n"] + inv.reshape(-1)
        ki, ko = key // len(v), key % len(v)
        ks = f[ki] / (f[ki] - f[ko])
        extra.append(v[ki] + ks[:, None] * (v[ko] - v[ki]))
        made["n"] += len(key)
        return np.where(on, i, got)

    one = t[k == 1]
    if len(one):
        r = np.argmax(ins[one], 1)
        i, o1, o2 = (one[np.arange(len(one)), (r + j) % 3] for j in range(3))
        c1, c2 = cross(i, o1), cross(i, o2)
        out.append(np.stack([i, c1, c2], 1))
    two = t[k == 2]
    if len(two):
        r = np.argmin(ins[two], 1)
        o, i1, i2 = (two[np.arange(len(two)), (r + j) % 3] for j in range(3))
        c1, c2 = cross(i1, o), cross(i2, o)
        out += [np.stack([i1, i2, c2], 1), np.stack([i1, c2, c1], 1)]
    v2 = np.concatenate([v, *extra])
    f2 = np.concatenate([f, np.zeros(len(v2) - len(f))])
    tris = np.concatenate(out)
    # the same cut point found from both sides of an edge is one point
    _uniq, first, inv = np.unique(np.round(v2[:, :3], 9), axis=0, return_index=True, return_inverse=True)
    tris = first[inv.reshape(-1)[tris]]
    tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])]
    area = np.linalg.norm(np.cross(v2[tris[:, 1], :3] - v2[tris[:, 0], :3], v2[tris[:, 2], :3] - v2[tris[:, 0], :3]), axis=1)
    tris = tris[area > 1e-13]
    used, inv = np.unique(tris, return_inverse=True)
    return v2[used], inv.reshape(-1, 3), f2[used]


def loops(t: np.ndarray, n: int) -> list[np.ndarray]:
    """The open edges of a mesh as closed rounds of points, the mesh on their left."""
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    code, back = e[:, 0].astype(np.int64) * n + e[:, 1], e[:, 1].astype(np.int64) * n + e[:, 0]
    e = e[~np.isin(code, back)]
    after: dict[int, list[int]] = {}
    for a, b in e.tolist():
        after.setdefault(a, []).append(b)
    out = []
    while after:
        start = next(iter(after))
        ring, at = [start], after[start].pop()
        if not after[start]:
            del after[start]
        while at != start and at in after:
            ring.append(at)
            nxt = after[at].pop()
            if not after[at]:
                del after[at]
            at = nxt
        if len(ring) > 2:
            out.append(np.array(ring))
    return out


def grid_tris(rows: int, cols: int, closed: bool) -> np.ndarray:
    m = cols if closed else cols - 1
    i, j = np.meshgrid(np.arange(rows - 1), np.arange(m), indexing="ij")
    a, b = (i * cols + j).ravel(), (i * cols + (j + 1) % cols).ravel()
    c, d = a + cols, b + cols
    even = ((i + j) % 2 == 0).ravel()[:, None]  # the diagonals take turns, so cuts and bends lean to neither side
    return np.concatenate([np.where(even, np.stack([a, c, d], 1), np.stack([a, c, b], 1)),
                           np.where(even, np.stack([a, d, b], 1), np.stack([b, c, d], 1))])  # fmt: skip


# -- a plate --------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Make:
    """How plates are finished (metres)."""

    thickness: float = 0.002
    edge: str = "rolled"
    edge_size: float = 0.0028  # the radius of the roll
    band: float = 0.0  # how wide the border is; 0: none
    lift: float = 0.0009  # how far it stands up
    detail: float = 0.005


def plate(x: np.ndarray, out: np.ndarray, keep: np.ndarray | None, make: Make, closed: bool = False, relief: np.ndarray | None = None,
          edge: str | None = None, band: float | None = None, free: np.ndarray | None = None,
          rim=None) -> Solid | None:  # fmt: skip
    """A plate over the grid ``x`` (rows, cols, 3), whose inside is that surface: its thickness goes outward. ``out``
    (rows, cols, 3): roughly which way is out. ``keep`` (rows, cols): 0 or more inside the outline, about metres from it.
    ``relief`` (rows, cols): metres it is raised by. ``free`` (rows, cols): how far each point is from an edge that shows
    what is under it, when that isn't every edge. ``rim``: says of points on the edge which are finished (rolled, with a border), when not
    all of it is: what slides under another plate has no room for that. None when nothing of it is left."""
    rows, cols = x.shape[:2]
    t = grid_tris(rows, cols, closed)
    p = x.reshape(-1, 3)
    n = normals(p, t)
    if np.einsum("ij,ij->", n, out.reshape(-1, 3)) < 0:
        t, n = t[:, ::-1], -n
    if relief is not None:
        p = p + relief.reshape(-1)[:, None] * n
        n = normals(p, t)
    cols_ = [p, n, np.full((len(p), 1), np.inf) if free is None else free.reshape(-1, 1)]
    v = np.concatenate(cols_, 1)
    v[:, 6] = np.minimum(v[:, 6], 1.0)
    if keep is not None:
        v, t, _ = clip(v, t, keep.reshape(-1))
    if len(t) < 4:
        return None
    t = _largest(t, len(v))
    used, inv = np.unique(t, return_inverse=True)
    v, t = v[used], inv.reshape(-1, 3)
    rings = loops(t, len(v))
    from scipy.spatial import KDTree

    def to_edge(q):
        dense = []
        for r in rings:
            a, b = v[r, :3], v[np.roll(r, -1), :3]
            k = max(int(np.ceil(np.linalg.norm(b - a, axis=1).max(initial=0.0) / 0.0015)), 1)
            s = (np.arange(k) / k)[None, :, None]
            dense.append((a[:, None] * (1 - s) + b[:, None] * s).reshape(-1, 3))
        line = np.concatenate(dense) if dense else np.zeros((0, 3))
        if rim is not None and len(line):
            line = line[rim(line)]
        return KDTree(line).query(q)[0] if len(line) else np.full(len(q), 1.0)

    make_edge = make.edge if edge is None else edge
    w = make.band if band is None else band
    th = make.thickness
    part = np.full(len(t), METAL)
    d = to_edge(v[:, :3])
    if w > 0 and rings and (d > w).any():
        width = np.concatenate([v, d[:, None]], 1)
        va, ta, _ = clip(width, t, w - d, 0.3)
        vb, tb, _ = clip(width, t, d - w, 0.3)
        v2, t = np.concatenate([va, vb]), np.concatenate([ta, tb + len(va)])
        part = np.r_[np.full(len(ta), TRIM), np.full(len(tb), METAL)]
        # both halves share the line between them: one surface, two metals
        _, first, same = np.unique(np.round(v2[:, :3] * 1e8).astype(np.int64), axis=0, return_index=True, return_inverse=True)
        v, d, t = v2[first, :7], v2[first, 7], same.reshape(-1)[t]
        whole = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])
        t, part = t[whole], part[whole]
        up = make.lift * smooth((w - d) / max(0.25 * w, 1e-6))
        rings = loops(t, len(v))
    elif w > 0:
        part[:], up = TRIM, np.zeros(len(v))
    else:
        up = np.zeros(len(v))
    n = unit(v[:, 3:6])
    p = v[:, :3]
    outer, inner = p + (th + up)[:, None] * n, p
    N = len(p)
    pts, tris, parts = [outer, inner], [t, t[:, ::-1] + N], [part, np.where(part == TRIM, METAL, part)]
    at = 2 * N
    ring_part = TRIM if w > 0 else METAL
    for r in rings:
        m = len(r)
        a, nr = p[r], n[r]
        along = unit(np.roll(a, -1, 0) - np.roll(a, 1, 0))
        side = unit(np.cross(along, nr))  # away from the plate
        mid = a + 0.5 * (th + up[r])[:, None] * nr
        ang = np.linspace(0, np.pi, 5)[1:-1]
        half = 0.5 * (th + up[r])[:, None]
        arc = np.stack([mid + half * (np.cos(q) * nr + np.sin(q) * side) for q in ang])  # from the outside round to the inside
        pts.append(arc.reshape(-1, 3))
        ids = [r, *(at + k * m + np.arange(m) for k in range(len(ang))), r + N]
        at += len(ang) * m
        for u, l_ in zip(ids[:-1], ids[1:], strict=True):
            u2, l2 = np.roll(u, -1), np.roll(l_, -1)
            tris += [np.stack([u, l_, l2], 1), np.stack([u, l2, u2], 1)]
            parts += [np.full(m, ring_part)] * 2
        done = np.ones(m) if rim is None else rim(a).astype(float)
        if make_edge != "plain" and done.any() and m * np.linalg.norm(np.roll(a, -1, 0) - a, axis=1).mean() > 14.0 * make.edge_size:  # not a breath hole's
            tube_p, tube_t = _roll(a, nr, side, th, make.edge_size, make_edge == "roped", done)
            pts.append(tube_p)
            tris.append(tube_t + at)
            parts.append(np.full(len(tube_t), ring_part))
            at += len(tube_p)
    deep = np.minimum(d, v[:, 6]) if free is None else v[:, 6]
    points, tri = np.concatenate(pts), np.concatenate(tris)
    # a strip of the rim that faces the wrong way would show as a dark line
    return Solid(points, tri, np.concatenate(parts), p + th * n, n, deep, t)


def _largest(t: np.ndarray, n: int) -> np.ndarray:
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    m = sp.csr_matrix((np.ones(2 * len(t)), (np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 2]])), (n, n))
    lab = connected_components(m, directed=False)[1][t[:, 0]]
    return t[lab == int(np.argmax(np.bincount(lab)))]


def _roll(a, n, side, th, r, roped, done) -> tuple[np.ndarray, np.ndarray]:
    """The edge turned outward round a wire: a round bead whose inside lies flush with the plate's. Where the edge isn't
    ``done`` (0..1 a point) it runs out inside the plate."""
    m, k = len(a), 8
    step = np.linalg.norm(np.roll(a, -1, 0) - a, axis=1)
    s = np.r_[0.0, np.cumsum(step)[:-1]]
    long = step.sum()
    rr = np.full((m, k), r)
    q = 2 * np.pi * np.arange(k) / k
    if roped:
        turns = max(round(long / (5.0 * r)), 1)
        rr = r * (1.0 + 0.22 * np.cos(2 * (2 * np.pi * turns * s[:, None] / long + q[None])))
    for _ in range(2):
        done = np.minimum(done, 0.5 * done + 0.25 * (np.roll(done, 1) + np.roll(done, -1)))
    size = np.maximum(done, 0.2 * th / r)
    rr = rr * size[:, None]
    mid = a + np.maximum(r * size, 0.5 * th)[:, None] * n
    x = mid[:, None] + rr[..., None] * (np.cos(q)[None, :, None] * n[:, None] + np.sin(q)[None, :, None] * side[:, None])
    i, j = np.meshgrid(np.arange(m), np.arange(k), indexing="ij")
    A, B = (i * k + j).ravel(), (((i + 1) % m) * k + j).ravel()
    C, D = (i * k + (j + 1) % k).ravel(), (((i + 1) % m) * k + (j + 1) % k).ravel()
    x = x.reshape(-1, 3)
    t = np.concatenate([np.stack([A, D, B], 1), np.stack([A, C, D], 1)])
    return x, _outward(x, t)


def _outward(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """A closed surface's triangles turned to face out (by the volume they hold)."""
    a, b, c = x[t[:, 0]], x[t[:, 1]], x[t[:, 2]]
    return t if np.einsum("ij,ij->", a, np.cross(b, c)) >= 0 else t[:, ::-1]


# -- small parts ----------------------------------------------------------------------------------------------------
def _frame(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.where(np.abs(n[:, [2]]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
    u = unit(np.cross(a, n))
    return u, np.cross(n, u)


def rivets(at: np.ndarray, n: np.ndarray, r: float, part: int = RIVET, tall: float = 0.62) -> Solid | None:
    """Round heads on a surface at ``at`` facing ``n``."""
    if not len(at):
        return None
    k = 10
    q = 2 * np.pi * np.arange(k) / k
    u, w = _frame(n)
    rows = [(1.0, -0.25), (1.0, 0.12), (0.72, 0.70)]  # (share of the radius, share of the height)
    ring = np.cos(q)[None, :, None] * u[:, None] + np.sin(q)[None, :, None] * w[:, None]
    x = [at[:, None] + r * a * ring + r * tall * h * n[:, None] for a, h in rows]
    x.append((at + r * tall * n)[:, None])
    p = np.concatenate(x, 1)
    j = np.arange(k)
    j2 = (j + 1) % k
    t = [np.concatenate([np.stack([a * k + j, a * k + j2, (a + 1) * k + j2], 1), np.stack([a * k + j, (a + 1) * k + j2, (a + 1) * k + j], 1)])
         for a in range(2)]  # fmt: skip
    t += [np.stack([2 * k + j, 2 * k + j2, np.full(k, 3 * k)], 1), np.stack([j2[1:-1], j[1:-1], np.zeros(k - 2, int)], 1)]
    one = np.concatenate(t)
    m = p.shape[1]
    tris = (one[None] + m * np.arange(len(at))[:, None, None]).reshape(-1, 3)
    return Solid(p.reshape(-1, 3), tris, np.full(len(tris), part))


def tube(path: np.ndarray, r: np.ndarray, part: int = METAL, sides: int = 14, up=(0.0, 0.0, 1.0), flat: float = 1.0) -> Solid:
    """A round bar along ``path`` whose radius at each point is ``r``, closed at both ends: spikes, horns, crests.
    ``flat``: how thick it is across, as a share of its width."""
    d = unit(np.gradient(path, axis=0))
    u = unit(np.cross(d[0], np.asarray(up, float)) if np.linalg.norm(np.cross(d[0], up)) > 1e-3 else np.cross(d[0], [1.0, 0.0, 0.0]))
    us = [u]
    for k in range(1, len(d)):  # carried along without turning
        u = us[-1] - d[k] * (us[-1] @ d[k])
        us.append(u / np.linalg.norm(u))
    us = np.array(us)
    w = np.cross(d, us)
    q = 2 * np.pi * np.arange(sides) / sides
    x = path[:, None] + r[:, None, None] * (flat * np.cos(q)[None, :, None] * us[:, None] + np.sin(q)[None, :, None] * w[:, None])
    m = len(path)
    p = np.concatenate([x.reshape(-1, 3), path[[0]], path[[-1]] + d[[-1]] * r[-1]])
    t = grid_tris(m, sides, True)
    j = np.arange(sides)
    caps = [np.stack([np.full(sides, m * sides), j, (j + 1) % sides], 1),
            np.stack([np.full(sides, m * sides + 1), (m - 1) * sides + (j + 1) % sides, (m - 1) * sides + j], 1)]  # fmt: skip
    t = np.concatenate([t, *caps])
    # (the caps face the way the sides do)
    t = _outward(p - p.mean(0), t)
    return Solid(p, t, np.full(len(t), part))


def strap(path: np.ndarray, n: np.ndarray, width: float, thick: float, buckle: bool = True) -> list[Solid]:
    """A leather band along ``path`` (its inside), facing ``n``, with a buckle at its middle."""
    d = unit(np.gradient(path, axis=0))
    n = unit(n - d * np.einsum("ij,ij->i", n, d)[:, None])
    w = np.cross(n, d)
    half, edge = 0.5 * width, 0.25 * thick
    ring = [(-half, 0.0), (half, 0.0), (half, thick - edge), (half - 2 * edge, thick), (-half + 2 * edge, thick), (-half, thick - edge)]
    x = np.stack([path + a * w + h * n for a, h in ring], 1)
    m, k = len(path), len(ring)
    p = x.reshape(-1, 3)
    t = grid_tris(m, k, True)
    fan = np.stack([np.zeros(k - 2, int), np.arange(1, k - 1), np.arange(2, k)], 1)
    t = np.concatenate([t, fan, (m - 1) * k + fan[:, ::-1]])
    out = [Solid(p, _outward(p - p.mean(0), t), np.full(len(t), STRAP))]
    if buckle:
        i = m // 2
        c, bar = path[i] + (thick + 0.0012) * n[i], 0.0016
        a, b = 0.62 * width, 0.42 * width
        q = 2 * np.pi * np.arange(20) / 20
        sq = lambda v: np.sign(v) * np.abs(v) ** 0.5  # noqa: E731
        loop = c + a * sq(np.cos(q))[:, None] * w[i] + b * sq(np.sin(q))[:, None] * d[i]
        out.append(_ring_bar(loop, bar, n[i]))
        out.append(tube(np.stack([c - b * d[i], c + 0.0008 * n[i], c + 1.05 * b * d[i]]), np.full(3, 0.8 * bar), RIVET, 8, n[i]))
    return out


def _ring_bar(loop: np.ndarray, r: float, up: np.ndarray) -> Solid:
    """A bar along a closed round of points."""
    m, k = len(loop), 8
    d = unit(np.roll(loop, -1, 0) - np.roll(loop, 1, 0))
    u = np.broadcast_to(up, d.shape)
    s = np.cross(d, u)
    q = 2 * np.pi * np.arange(k) / k
    x = (loop[:, None] + r * (np.cos(q)[None, :, None] * u[:, None] + np.sin(q)[None, :, None] * s[:, None])).reshape(-1, 3)
    t = np.concatenate([grid_tris(m, k, True), _last_row(m, k)])
    return Solid(x, _outward(x - x.mean(0), t), np.full(len(t), RIVET))


def _last_row(m: int, k: int) -> np.ndarray:
    """The triangles between the last and the first ring of a closed bar."""
    j = np.arange(k)
    a, b, c, d = (m - 1) * k + j, (m - 1) * k + (j + 1) % k, j, (j + 1) % k
    return np.concatenate([np.stack([a, c, d], 1), np.stack([a, d, b], 1)])


def along_edge(s: Solid, gap: float, inset: float, only=None) -> tuple[np.ndarray, np.ndarray]:
    """(points, normals) every ``gap`` metres along the edges of a plate, ``inset`` in from them: where its rivets go.
    ``only`` (points -> bool): which places to keep."""
    from scipy.spatial import KDTree

    pts, nrm = [], []
    tree = KDTree(s.skin)
    for r in loops(s.faces, len(s.skin)):
        a, n = s.skin[r], s.normal[r]
        step = np.linalg.norm(np.roll(a, -1, 0) - a, axis=1)
        long = step.sum()
        if long < 3 * gap:
            continue
        at = np.r_[0.0, np.cumsum(step)]
        want = (np.arange(round(long / gap)) + 0.5) * long / round(long / gap)
        q = np.stack([np.interp(want, at, np.r_[a[:, k], a[0, k]]) for k in range(3)], 1)
        side = unit(np.cross(unit(np.roll(a, -1, 0) - np.roll(a, 1, 0)), n))
        si = np.stack([np.interp(want, at, np.r_[side[:, k], side[0, k]]) for k in range(3)], 1)
        q = q - inset * unit(si)
        far, i = tree.query(q)
        up = np.einsum("ij,ij->i", q - s.skin[i], s.normal[i])
        q = q - up[:, None] * s.normal[i]
        ok = (far < 0.012) & (s_edge(s, i) > 0.4 * inset)
        pts.append(q[ok])
        nrm.append(s.normal[i][ok])
    if not pts:
        return np.zeros((0, 3)), np.zeros((0, 3))
    q, n = np.concatenate(pts), np.concatenate(nrm)
    if only is not None and len(q):
        k = only(q)
        q, n = q[k], n[k]
    return q, n


def s_edge(s: Solid, i: np.ndarray) -> np.ndarray:
    """How far points ``i`` of a plate's middle are from its edge."""
    from scipy.spatial import KDTree

    r = np.concatenate([x for x in loops(s.faces, len(s.skin))] or [np.zeros(0, int)])
    return KDTree(s.skin[r]).query(s.skin[i])[0] if len(r) else np.full(len(i), 1.0)


def emblem(kind: str, big: float, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """0 or more inside an emblem ``2 big`` tall, about metres from its outline. ``u``: to the side, ``v``: up."""
    ray = lambda along, beside, long, wide: (wide * (1 - np.abs(along) / long) - np.abs(beside)) * long / np.hypot(long, wide)  # noqa: E731
    if kind == "diamond":
        return ray(v, u, big, 0.62 * big)
    if kind == "cross":
        arm = lambda along, beside: np.minimum(big - np.abs(along), big * (0.12 + 0.26 * (along / big) ** 2) - np.abs(beside))  # noqa: E731
        return np.maximum(arm(v, u), arm(u, v))
    s, d = (u + v) / np.sqrt(2), (u - v) / np.sqrt(2)
    return np.stack([ray(v, u, big, 0.17 * big), ray(u, v, 0.9 * big, 0.17 * big), ray(s, d, 0.68 * big, 0.14 * big), ray(d, s, 0.68 * big, 0.14 * big)]).max(0)
