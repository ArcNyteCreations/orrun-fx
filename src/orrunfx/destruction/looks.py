# SPDX-License-Identifier: GPL-3.0-or-later
"""How broken pieces look in a render: relief on the broken faces, what is inside the material, and shard shapes.

The solver's pieces are coarse (a wall in 60 pieces). A render needs a crack that wanders on the outside and a rough,
stony face where it opened. Both come from one displacement field over the solid's **rest** position (``relief``): a
point of a crack moves the same way whichever piece it belongs to, so glued neighbours still fit, and a piece cut from
another keeps the surface it had. Points on the outside move only within the outside's own planes.

``shade`` sorts triangles into the material's parts by rest position: stones and paste in concrete, early and late wood
in the rings of timber, the layers of stone. Each part is a colour of its own on the material's ``interior`` look.

``shard_shapes`` are the small chunks: a few dozen unit shapes per material, picked and turned per chunk.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .fracture import Piece, fbm, gradient_noise


@dataclass(frozen=True)
class Relief:
    height: float  # of the relief, as a share of its longest wave
    wave: float  # longest wave, as a share of a piece's size
    octaves: int = 4
    along: float = 1.0  # waves this many times longer along the grain (wood fibres)


#: By fracture style. Glass breaks into smooth faces and straight cracks.
RELIEF = {"concrete": Relief(0.16, 0.45), "voronoi": Relief(0.10, 0.5), "stone": Relief(0.11, 0.5),
          "wood": Relief(0.22, 0.2, 3, 9.0)}

#: Parts of a broken face by interior look: (name, linear colour, roughness). The first is the ground the rest sit in.
PARTS = {
    "concrete_broken": (("paste", (0.50, 0.485, 0.455), 0.95), ("paste dark", (0.40, 0.385, 0.36), 0.95),
                        ("stone grey", (0.27, 0.265, 0.26), 0.75), ("stone brown", (0.31, 0.235, 0.17), 0.75),
                        ("stone pale", (0.60, 0.57, 0.52), 0.7)),
    "brick_broken": (("clay", (0.46, 0.165, 0.085), 0.95), ("clay dark", (0.33, 0.11, 0.06), 0.95),
                     ("grit", (0.55, 0.42, 0.33), 0.85)),
    "granite_broken": (("feldspar", (0.52, 0.49, 0.46), 0.7), ("quartz", (0.36, 0.36, 0.37), 0.5),
                       ("mica", (0.06, 0.06, 0.065), 0.45), ("pink", (0.50, 0.36, 0.31), 0.7)),
    "stone": (("bed", (0.46, 0.44, 0.40), 0.9), ("bed dark", (0.36, 0.34, 0.31), 0.9)),
    "gypsum": (("gypsum", (0.80, 0.79, 0.76), 0.95), ("gypsum grey", (0.68, 0.67, 0.65), 0.95)),
    "oak_split": (("early wood", (0.56, 0.38, 0.205), 0.7), ("late wood", (0.36, 0.215, 0.10), 0.65)),
    "cast_iron_broken": (("grain", (0.20, 0.20, 0.205), 0.55), ("grain dark", (0.12, 0.12, 0.125), 0.6)),
    "steel_torn": (("torn", (0.42, 0.415, 0.41), 0.45),),
}
STONES = {"concrete_broken": 0.022, "brick_broken": 0.009, "granite_broken": 0.010}  # m, spacing of what is in it


def refine(v: np.ndarray, f: np.ndarray, tags: tuple[np.ndarray, ...], edge: float, budget: int = 400_000,
           coarse: float = 1.0):
    """Split every triangle edge longer than ``edge`` at its middle, again and again; the mesh stays closed. An edge is
    split by its own length only, so an edge two pieces share gets the same points in both. With ``coarse`` above 1, edges with no face of ``tags[0]`` beside them may be that much longer.
    Stops at ``budget`` faces."""
    v, f = np.asarray(v, float), np.asarray(f, np.int64)
    for _ in range(12):
        e = np.sort(np.stack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 1).reshape(-1, 2), axis=1)
        key, back = np.unique(e[:, 0] * len(v) + e[:, 1], return_inverse=True)
        a, b = key // len(v), key % len(v)
        limit = np.full(len(key), edge)
        if coarse > 1.0:
            fine = np.zeros(len(key), bool)
            fine[back.reshape(-1, 3)[tags[0]].ravel()] = True
            limit[~fine] = coarse * edge
        cut = np.linalg.norm(v[a] - v[b], axis=1) > limit
        if not cut.any() or len(f) + 2 * int(cut.sum()) > budget:
            break
        at = np.full(len(key), -1, np.int64)
        at[cut] = len(v) + np.arange(int(cut.sum()))
        m = at[back].reshape(-1, 3)  # the middles of ab, bc, ca
        v = np.concatenate([v, 0.5 * (v[a[cut]] + v[b[cut]])])
        n = (m >= 0).sum(1)
        out, src = [f[n == 0]], [np.flatnonzero(n == 0)]
        for turn in range(3):  # turned so that one cut is on ab, or the one uncut edge is ca
            t, u = np.roll(f, -turn, 1), np.roll(m, -turn, 1)
            i = np.flatnonzero((n == 1) & (u[:, 0] >= 0))
            A, B, C, ab = t[i, 0], t[i, 1], t[i, 2], u[i, 0]
            out += [np.stack([A, ab, C], 1), np.stack([ab, B, C], 1)]
            src += [i, i]
            i = np.flatnonzero((n == 2) & (u[:, 2] < 0))
            A, B, C, ab, bc = t[i, 0], t[i, 1], t[i, 2], u[i, 0], u[i, 1]
            out += [np.stack([ab, B, bc], 1), np.stack([A, ab, bc], 1), np.stack([A, bc, C], 1)]
            src += [i, i, i]
        i = np.flatnonzero(n == 3)
        A, B, C, (ab, bc, ca) = f[i, 0], f[i, 1], f[i, 2], m[i].T
        out += [np.stack(t, 1) for t in ((A, ab, ca), (ab, B, bc), (ca, bc, C), (ab, bc, ca))]
        src += [i] * 4
        f, k = np.concatenate(out), np.concatenate(src)
        tags = tuple(t[k] for t in tags)
    return v, f, tags


def relief(x: np.ndarray, style: str, size: float, grain=None, seed: int = 0) -> np.ndarray:
    """How far each rest point (N, 3) of a crack moves: a smooth random vector of its position alone. ``size``: the
    solid's usual piece [m], the same for all its pieces."""
    r = RELIEF.get(style)
    if r is None:
        return np.zeros_like(x)
    wave = r.wave * size
    p = x / wave
    g = None
    if r.along > 1.0:
        g = np.asarray(grain if grain is not None else (0.0, 0.0, 1.0), float)
        g = g / np.linalg.norm(g)
        p = p - (1.0 - 1.0 / r.along) * np.outer(p @ g, g)
    d = np.stack([fbm(p, seed * 7919 + 131 * k + 5, r.octaves) for k in range(3)], 1)
    if g is not None:  # split fibres end at different heights: far along the grain, little across it
        d = d + 2.5 * np.outer(d @ g, g)
    return r.height * wave * d


def _outside_normals(v: np.ndarray, f: np.ndarray, inside: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Up to six unit normals (V, 6, 3; flat faces give a point some near-copies) of the outside faces at each point, and how many there are."""
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    out, count = np.zeros((len(v), 6, 3)), np.zeros(len(v), np.int64)
    fo, no = f[~inside], n[~inside]
    vid = fo.T.ravel()
    nn = np.tile(no, (3, 1))
    # distinct directions a point has: sorted by point, then rounded normal, first of each kept
    key = np.concatenate([vid[:, None], np.round(nn * 50).astype(np.int64)], 1)
    _, first = np.unique(key, axis=0, return_index=True)
    vid, nn = vid[first], nn[first]
    start = np.searchsorted(vid, np.arange(len(v)))
    k = np.arange(len(vid)) - start[vid]
    ok = k < 6
    out[vid[ok], k[ok]] = nn[ok]
    np.maximum.at(count, vid[ok], k[ok] + 1)
    return out, count


def _within(d: np.ndarray, normals: np.ndarray, count: np.ndarray) -> np.ndarray:
    """``d`` with its part along each point's outside normals taken out (they are made square to each other first)."""
    d, basis = d.copy(), np.zeros_like(normals)
    for k in range(normals.shape[1]):
        n = normals[:, k].copy()
        for j in range(k):
            n -= np.einsum("ij,ij->i", n, basis[:, j])[:, None] * basis[:, j]
        ln = np.linalg.norm(n, axis=1)
        use = (count > k) & (ln > 0.05)
        n[use] /= ln[use, None]
        n[~use] = 0.0
        basis[:, k] = n
        d -= np.einsum("ij,ij->i", d, n)[:, None] * n
    return d


@dataclass
class RenderPiece:
    """A piece as a render draws it, relative to its centre: ``part`` per face is -1 outside, else into PARTS."""

    vertices: np.ndarray
    faces: np.ndarray
    part: np.ndarray


def render_piece(p: Piece, style: str, interior: str, size: float, edge: float, grain=None, seed: int = 0,
                 pattern: dict | None = None) -> RenderPiece:
    """The piece with relief on its cracks, in triangles no longer than ``edge``."""
    inside = np.asarray(p.interior, bool)
    if not inside.any():
        return RenderPiece(np.asarray(p.vertices, float), np.asarray(p.faces, np.int64), np.full(len(p.faces), -1))
    v, f, (inside,) = refine(p.vertices, p.faces, (inside,), edge, coarse=3.0)
    rest = v + p.centre
    part = np.where(inside, shade(rest[f].mean(1), interior, pattern, seed, grain), -1)
    d = relief(rest, style, size, grain, seed)
    if d.any():
        normals, count = _outside_normals(v, f, inside)
        out = np.zeros(len(v), bool)
        out[f[~inside]] = True
        crack = np.zeros(len(v), bool)
        crack[f[inside]] = True
        flat = _within(d, normals, count)
        if out.any():
            from scipy.spatial import cKDTree

            reach = 0.5 * RELIEF[style].wave * size
            rim = out & crack
            far = np.full(len(v), np.inf)
            if rim.any():
                far, near = cKDTree(v[rim]).query(v, distance_upper_bound=reach)
                hit = np.isfinite(far)
                # behind the rim a crack may not come out through the outside: that part of the push grows from nothing
                src = np.flatnonzero(rim)[near[hit]]
                t = np.clip(far[hit] / reach, 0.0, 1.0)[:, None]
                held = _within(d[hit], normals[src], count[src])
                both = held + (3 * t * t - 2 * t**3) * (d[hit] - held)
                d[hit] = np.where(out[hit, None], flat[hit], both)
            # the outside itself: moved along with the rim, still again away from it
            t = np.clip(1.0 - np.minimum(far, reach) / reach, 0.0, 1.0)[:, None]
            d[out] = (flat * t)[out]
            if rim.any():  # and no crack point may end up in front of the outside plane nearest to it
                c, skin = np.flatnonzero(crack & ~out), np.flatnonzero(out)
                tree = cKDTree(v[skin])
                for at in (v[c], v[c] + d[c]):  # nearest from where it was, then from where it went
                    src = skin[tree.query(at)[1]]
                    for k in range(normals.shape[1]):
                        n = normals[src, k]
                        was = np.einsum("ij,ij->i", v[c] - v[src], n)
                        now = was + np.einsum("ij,ij->i", d[c], n)
                        d[c] -= np.maximum(now - np.maximum(was, 0.0), 0.0)[:, None] * n
        v = v + d
    return RenderPiece(v, f, part)


def shade(x: np.ndarray, interior: str, pattern: dict | None = None, seed: int = 0, grain=None) -> np.ndarray:
    """Which of ``PARTS[interior]`` each rest point (N, 3) is."""
    parts = PARTS.get(interior)
    n = len(x)
    if parts is None or len(parts) < 2 or not n:
        return np.zeros(n, np.int64)
    if pattern is not None:  # rings and layers: the last third of each is the dark one
        from ..fields.inside import pattern_value

        u = pattern_value(pattern, x)
        return ((u - np.floor(u)) > 0.66).astype(np.int64)
    if interior == "oak_split":
        g = np.asarray(grain if grain is not None else (0.0, 0.0, 1.0), float)
        along = np.outer(x @ g, g) / float(g @ g)
        return (gradient_noise(140.0 * (x - along) + 6.0 * along, seed + 3) > 0.15).astype(np.int64)
    if interior == "stone":
        w = x[:, 2] / 0.03 + 0.8 * gradient_noise(x / 0.2, seed + 3)
        return ((w - np.floor(w)) > 0.7).astype(np.int64)
    out = (fbm(x / 0.05, seed + 7, 2) > 0.12).astype(np.int64) if len(parts) > 1 else np.zeros(n, np.int64)
    if interior not in STONES:
        return out
    d, which, rad = _cells(x / STONES[interior], seed)
    first = 1 if interior == "granite_broken" else 2
    hit = d < rad
    if interior == "granite_broken":
        out[:] = 0
    out[hit] = first + (which[hit] % (len(parts) - first))
    return out


def _cells(p: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The nearest of one random point per unit cell: distance over its stone's size, a number for it, the size."""
    i0 = np.floor(p).astype(np.int64)
    best, which, rad = np.full(len(p), np.inf), np.zeros(len(p), np.int64), np.zeros(len(p))
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                c = i0 + (dx, dy, dz)
                h = (c[:, 0] * 73856093) ^ (c[:, 1] * 19349663) ^ (c[:, 2] * 83492791) ^ (seed * 2654435761)
                h = ((h ^ (h >> 13)) * 1274126177) & 0x7FFFFFFF
                h = h ^ (h >> 11)
                at = c + np.stack([(h & 255), (h >> 8) & 255, (h >> 16) & 255], 1) / 255.0
                r = 0.18 + 0.34 * ((h >> 5) & 127) / 127.0
                d = np.linalg.norm(p - at, axis=1)
                take = d - r < best - rad
                best = np.where(take, d, best)
                rad = np.where(take, r, rad)
                which = np.where(take, (h >> 7) & 1023, which)
    return best, which, rad


# -- shards ---------------------------------------------------------------------------------------------------------
SHAPES = 24  # different ones a material has
#: half sizes of a shard across its three axes, over the radius it collides with
FORM = {"glass": (1.9, 1.2, 0.22), "wood": (3.6, 0.55, 0.45), "stone": (1.35, 1.1, 0.6), "concrete": (1.15, 1.0, 0.85),
        "voronoi": (1.1, 1.0, 0.9)}


@lru_cache(maxsize=16)
def shard_shapes(style: str, fine: bool = True) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """``SHAPES`` closed shapes (vertices (V, 3), faces (F, 3)) of a shard that collides as a ball of radius 1."""
    from scipy.spatial import ConvexHull

    form = np.array(FORM.get(style, FORM["voronoi"]))
    rng = np.random.default_rng(1234)
    out = []
    for k in range(SHAPES):
        if style == "glass":  # a flat splinter of the pane: an outline of 3 to 5 corners, two flat faces
            n = int(rng.integers(3, 6))
            a = np.sort(rng.uniform(0, 2 * np.pi, n)) + np.arange(n) * 0.02
            ring = np.stack([np.cos(a), np.sin(a)], 1) * rng.uniform(0.6, 1.0, (n, 1))
            pts = np.concatenate([np.c_[ring, np.full(n, z)] for z in (-1.0, 1.0)])
        else:
            n = int(rng.integers(9, 14))
            pts = rng.normal(size=(n, 3))
            pts /= np.linalg.norm(pts, axis=1, keepdims=True)
            pts *= rng.uniform(0.75, 1.0, (n, 1))
        pts = pts * form * rng.uniform(0.8, 1.15, 3)
        h = ConvexHull(pts)
        used = np.unique(h.simplices)
        back = np.full(len(pts), -1)
        back[used] = np.arange(len(used))
        v, f = pts[used], back[h.simplices]
        c = v.mean(0)
        flip = np.einsum("ij,ij->i", np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), v[f[:, 0]] - c) < 0
        f[flip] = f[flip][:, ::-1]
        if fine and style not in ("glass",):  # broken, not faceted
            v, f, _ = refine(v, f, (), 0.75)
            d = np.stack([gradient_noise(v * 1.7 + 9.1 * j, 77 * k + j) for j in range(3)], 1)
            v = v + 0.16 * d
        out.append((v - v.mean(0), f.astype(np.int64)))
    return tuple(out)
