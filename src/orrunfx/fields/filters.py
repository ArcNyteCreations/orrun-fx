# SPDX-License-Identifier: GPL-3.0-or-later
"""Grid filters on a field (node Field Filter) and the field health measure.

A filter samples the field on a grid aligned to the band lattice, changes the grid and stores the difference as a
thin-band correction (splatchar ``band`` kind, 8^3 tiles near the surface), so the result is a field again and
the filter re-runs when its input changes. Filters:

- fillet: rounds every inside (concave) corner to the radius and leaves outside corners alone: a morphological
  closing (grow by r, re-measure the distance, shrink by r), the OpenVDB "fillet" rule done exactly.
- round: the opposite, rounds outside corners only (an opening: shrink, re-measure, grow).
- smooth: mean-curvature flow over ``radius`` (``steps`` blur + re-measure passes); laplacian and gaussian
  blurs; median (removes specks).
- redistance: re-measures the distance to the surface, so |grad| = 1 in the band.

A correction to a field with a crease carries the crease's kink through the new surface (streaks along a fillet).
Version 2 of the node stores fillet, round and the blurs as the new surface's own distances (``rounded``, ``whole``).

Re-measuring uses surface points (each grid vertex near the surface moved onto it along the gradient) and a k-d
tree: sub-cell exact, unlike a voxel distance transform. ``measure`` reports volume, area and distance health
(|grad| spread in the band) for any field: the gate every new modifier is checked with.
"""

from __future__ import annotations

import numpy as np

class Fast:
    """A field read through its compiled program: a filter asks for distances thousands of times."""

    def __init__(self, f):
        from ..unified import sdf_native

        self.bounds, self.distance = f.bounds, sdf_native.compiled(f) or f.distance


FILTERS = ("fillet", "round", "smooth", "laplacian", "gaussian", "median", "redistance")
MAX_CELLS = 768  # grid vertices along the longest side


def grid(f, cell: float, pad: float) -> tuple[np.ndarray, np.ndarray]:
    """Vertex indices origin (on the cell lattice) and the field sampled there: (i0, d[nx, ny, nz])."""
    lo, hi = f.bounds()
    i0 = np.floor((np.asarray(lo) - pad) / cell).astype(np.int64)
    i1 = np.ceil((np.asarray(hi) + pad) / cell).astype(np.int64)
    n = i1 - i0 + 1
    if int(n.max()) > MAX_CELLS:
        raise ValueError(f"filter grid too fine ({int(n.max())} cells on a side): use a larger cell")
    axes = [(i0[a] + np.arange(n[a])) * cell for a in range(3)]
    P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return i0, f.distance(P).reshape(tuple(n))


def _grad(d: np.ndarray, cell: float) -> np.ndarray:
    return np.stack(np.gradient(d, cell), -1)


def redistance(d: np.ndarray, cell: float, band: float | None = None) -> np.ndarray:
    """Exact distance to the zero level of ``d`` (signed like ``d``), from surface points and a k-d tree."""
    from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

    g = _grad(d, cell)
    gn = np.linalg.norm(g, axis=-1)
    near = np.abs(d) < 1.5 * cell
    idx = np.argwhere(near)
    if len(idx) == 0:
        return d.copy()
    P = idx * cell
    nrm = g[near] / np.maximum(gn[near], 1e-12)[:, None]
    S = P - (d[near] / np.maximum(gn[near], 1e-12))[:, None] * nrm  # one Newton step onto the surface
    # refine: a second step with the field interpolated at the moved points
    S = S - (_interp(d, cell, S) / np.maximum(_interp_norm(g, cell, S), 1e-12))[:, None] * nrm
    tree = cKDTree(S)
    lim = np.inf if band is None else band
    out = d.copy()
    sel = np.abs(d) <= lim  # |d| is at most the true distance, so points past the band stay past it
    dist, _ = tree.query(np.argwhere(sel) * cell, distance_upper_bound=lim, workers=-1)
    out[sel] = np.sign(d[sel]) * np.where(np.isfinite(dist), dist, np.abs(d[sel]))
    return out


def _interp(d: np.ndarray, cell: float, P: np.ndarray) -> np.ndarray:
    from scipy.ndimage import map_coordinates

    return map_coordinates(d, (P / cell).T, order=1, mode="nearest")


def _interp_norm(g: np.ndarray, cell: float, P: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.stack([_interp(g[..., a], cell, P) for a in range(3)], -1), axis=-1)


def apply(f, kind: str, cell: float, radius: float = 0.0, steps: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run a filter on the field: (i0, input grid, filtered grid). ``radius`` is the fillet/round radius or the
    blur size."""
    from scipy import ndimage

    if kind not in FILTERS:
        raise ValueError(f"filter must be one of {FILTERS}, got {kind!r}")
    pad = max(radius, 0.0) * 2 + 8 * cell
    i0, d = grid(f, cell, pad)
    band = 2 * max(radius, 0.0) + 8 * cell
    if kind == "fillet":
        out = redistance(d - radius, cell, band) + radius
    elif kind == "round":
        out = redistance(d + radius, cell, band) - radius
    elif kind == "smooth":
        # mean-curvature flow by diffusion + re-measure passes (threshold dynamics, Merriman-Bence-Osher): on a
        # distance field a blur moves the surface at its mean curvature; re-measuring keeps |grad| = 1 between passes
        sig = max(radius, cell) / np.sqrt(max(steps, 1)) / cell
        out = d
        n = max(steps, 1)
        for i in range(n):  # between passes only the blur's reach needs re-measuring
            b = band if i == n - 1 else 3 * sig * cell + 3 * cell
            out = redistance(ndimage.gaussian_filter(out, sig, mode="nearest"), cell, b)
    elif kind == "laplacian":
        out = d.copy()
        for _ in range(steps):
            out = out + 0.15 * ndimage.laplace(out, mode="nearest")
        out = redistance(out, cell, band)
    elif kind == "gaussian":
        out = redistance(ndimage.gaussian_filter(d, max(radius / cell, 0.5), mode="nearest"), cell, band)
    elif kind == "median":
        size = max(3, int(round(2 * radius / cell)) | 1)
        out = redistance(ndimage.median_filter(d, size=size, mode="nearest"), cell, band)
    else:
        out = redistance(d, cell, band)
    return i0, d, out


def to_band(i0: np.ndarray, base: np.ndarray, out: np.ndarray, cell: float, reach: float):
    """A BandStore holding out - base on the tiles near either surface, faded to 0 at ``reach``."""
    from splatchar.model.band import SPAN, TILE, BandStore

    corr = out - base
    fade = np.clip((reach - np.minimum(np.abs(base), np.abs(out))) / (2 * cell), 0.0, 1.0)
    corr = corr * fade
    store = BandStore(cell)
    shape = np.array(base.shape)
    t_lo = np.floor(i0 / SPAN).astype(np.int64)
    t_hi = np.floor((i0 + shape - 1) / SPAN).astype(np.int64)
    for tx in range(t_lo[0], t_hi[0] + 1):
        for ty in range(t_lo[1], t_hi[1] + 1):
            for tz in range(t_lo[2], t_hi[2] + 1):
                v0 = np.array([tx, ty, tz]) * SPAN - i0
                if np.any(v0 < 0) or np.any(v0 + TILE > shape):
                    continue  # a tile only partly on the grid: only far from the surface (grid padded)
                blk = corr[v0[0] : v0[0] + TILE, v0[1] : v0[1] + TILE, v0[2] : v0[2] + TILE]
                if np.abs(blk).max() < 1e-7:
                    continue
                store.set_vertices((tx, ty, tz), np.ascontiguousarray(blk, np.float32))
    store.sync()
    return store


def measure(f, cell: float | None = None) -> dict:
    """Volume, surface area and distance health of a field: |grad| in the band (max, mean, share within 5 % of
    1) and the Lipschitz excess (max |grad| - 1 outside and within 4 cells inside; must stay <= 0.05 so tracing
    never steps through the surface)."""
    lo, hi = f.bounds()
    if cell is None:
        cell = float(np.max(np.asarray(hi) - lo)) / 96
    _, d = grid(f, cell, 3 * cell)
    g = np.linalg.norm(_grad(d, cell), axis=-1)
    band = np.abs(d) < 2 * cell
    eps = 1.5 * cell
    h = np.clip(0.5 - d / (2 * eps), 0, 1)  # smoothed inside indicator
    delta = np.where(np.abs(d) < eps, (1 + np.cos(np.pi * d / eps)) / (2 * eps), 0.0)
    # the slope between neighbours outside or near the surface (deep inside, culled booleans hold a bound only)
    steps = []
    for a in range(3):
        lo_d = np.minimum(np.delete(d, -1, axis=a), np.delete(d, 0, axis=a))
        diff = np.abs(np.diff(d, axis=a))
        steps.append(float(diff[lo_d > -4 * cell].max(initial=0.0)) / cell)
    return {
        "volume": float(h.sum() * cell**3),
        "area": float((delta * g).sum() * cell**3),
        "grad_max": float(max(steps)),
        "grad_mean_band": float(g[band].mean()) if band.any() else 0.0,
        "grad_ok_share": float((np.abs(g[band] - 1) < 0.05).mean()) if band.any() else 1.0,
        "lipschitz_excess": float(max(steps) - 1.0),
        "cell": float(cell),
    }


# -- version 2: the new surface measured to itself ------------------------------------------------------------------

_CREASE = np.cos(np.radians(20.0))  # neighbouring surface points whose normals turn more may have a crease between


def _normals(f, p: np.ndarray, h: float) -> np.ndarray:
    e = np.eye(3) * h
    d = f.distance(np.concatenate([p + e[0], p - e[0], p + e[1], p - e[1], p + e[2], p - e[2]])).reshape(6, -1)
    g = np.stack([d[0] - d[1], d[2] - d[3], d[4] - d[5]], 1)
    return g / np.maximum(np.linalg.norm(g, axis=1), 1e-30)[:, None]


def level_surface(f, level: float, P: np.ndarray, cell: float):
    """Points on the surface f = level near the grid vertices ``P``: (points, normals) on its faces, and (points,
    directions) along its creases, both exact (found on the field itself, never between grid values)."""
    return creases(f, level, P, cell)[:4]


def creases(f, level: float, P: np.ndarray, cell: float):
    """``level_surface``, then for every crease point the normals of its two faces and whether it is an outside edge."""
    from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

    h = 0.01 * cell
    S = P
    for _ in range(3):
        N = _normals(f, S, h)
        S = S - (f.distance(S) - level)[:, None] * N
    ok = np.abs(f.distance(S) - level) < 0.01 * cell
    S = S[ok]
    N = _normals(f, S, h)
    none = np.zeros((0, 3))
    if len(S) < 2:
        return S, N, none, none, none, none, np.zeros(0, bool)
    pairs = cKDTree(S).query_pairs(1.25 * cell, output_type="ndarray")
    pairs = pairs[(N[pairs[:, 0]] * N[pairs[:, 1]]).sum(1) < _CREASE]
    if not len(pairs):
        return S, N, none, none, none, none, np.zeros(0, bool)
    a, b, na, nb = S[pairs[:, 0]], S[pairs[:, 1]], N[pairs[:, 0]], N[pairs[:, 1]]
    for _ in range(8):  # where along the pair the normal changes over
        m = 0.5 * (a + b)
        nm = _normals(f, m, h)
        first = (nm * na).sum(1) > (nm * nb).sum(1)
        a, b = np.where(first[:, None], m, a), np.where(first[:, None], b, m)
    x = 0.5 * (a + b)
    for _ in range(3):  # onto both faces at once, each read a little to its own side
        t = na - nb
        t /= np.maximum(np.linalg.norm(t, axis=1), 1e-12)[:, None]
        side = 4 * h * t
        q0, q1 = x + side, x - side
        n0, n1 = _normals(f, q0, h), _normals(f, q1, h)
        r0 = f.distance(q0) - level - (n0 * side).sum(1)
        r1 = f.distance(q1) - level + (n1 * side).sum(1)
        c = (n0 * n1).sum(1)
        det = np.maximum(1.0 - c * c, 1e-4)
        x = x - ((r0 - c * r1) / det)[:, None] * n0 - ((r1 - c * r0) / det)[:, None] * n1
    along = np.cross(n0, n1)
    size = np.linalg.norm(along, axis=1)
    good = ((n0 * n1).sum(1) < _CREASE) & (np.abs(f.distance(x) - level) < 0.02 * cell) & (size > 1e-3)
    outside = ((n0 - n1) * (na - nb)).sum(1) > 0  # each side of an outside edge reads its own face's normal
    return S, N, x[good], along[good] / size[good][:, None], n0[good], n1[good], outside[good]


def _to_surface(f, level: float, q: np.ndarray, surf, cell: float) -> np.ndarray:
    """The distance from ``q`` to the surface ``surf`` (``level_surface``): to the nearest face point's plane and the
    nearest crease point's line, where their feet are on the surface, else to the points."""
    from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

    S, N, X, T = surf
    best = np.full(len(q), np.inf)
    for pts, dirs, line in ((S, N, False), (X, T, True)):
        if not len(pts):
            continue
        near = cKDTree(pts).query(q, k=min(2, len(pts)), workers=-1)
        for d, i in zip(*(np.reshape(a, (len(q), -1)).T for a in near), strict=True):
            v = q - pts[i]
            along = (v * dirs[i]).sum(1)[:, None] * dirs[i]
            slide = along if line else v - along
            foot = pts[i] + slide
            to = np.linalg.norm(q - foot, axis=1)
            ok = (np.linalg.norm(slide, axis=1) < 1.5 * cell) & (to < best)
            ok[ok] = np.abs(f.distance(foot[ok]) - level) < 0.05 * cell
            best = np.minimum(best, np.where(ok, to, d))
    return best


def rounded(f, kind: str, cell: float, radius: float):
    """Fillet or round as a store of the new surface's own distances, to join with the field by min (fillet only adds
    material) or max (round only takes it away): (store, op), the store empty when no corner is tighter than the
    radius. Its cells are half ``cell``, kept only where the surface changed; everywhere else the field itself is
    read, so other corners stay exactly as sharp as they are."""
    from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]
    from splatchar.model.band import SPAN, TILE, BandStore

    s = 1.0 if kind == "fillet" else -1.0
    i0, d = grid(f, cell, max(radius, 0.0) * 2 + 8 * cell)
    fine = 0.5 * cell
    store = BandStore(fine)
    near = np.argwhere(np.abs(d - s * radius) < 1.0 * cell)
    if radius <= 0.0 or not len(near):
        return store, "min" if s > 0 else "max"
    surf = level_surface(f, s * radius, (near + i0) * cell, cell)
    deep = 6 * cell  # farther in than this no one reads the surface: stores hold level there, so they have no steps
    reach = radius + deep

    def closed(p):
        """(field, closed field) at p; the same where the closing changes nothing or is not looked at."""
        b = f.distance(p)
        out = b.copy()
        at = np.flatnonzero((s * b < radius) & (s * b > -reach))
        new = s * (radius - _to_surface(f, s * radius, p[at], surf, cell))
        new = s * np.maximum(s * new, -deep)
        moved = s * (b[at] - new) > 0.02 * cell
        out[at[moved]] = new[moved]
        return b, out

    # what changes is nearer to a crease of the moved-out surface than to its faces: only tiles by one are looked at
    X = surf[2]
    if not len(X):
        return store, "min" if s > 0 else "max"
    size = SPAN * fine
    far = radius + deep + 0.9 * size  # to a tile's middle
    lo, hi = (np.floor((x - far) / size).astype(np.int64) for x in (X.min(0), X.max(0) + 2 * far))
    t = np.stack(np.meshgrid(*[np.arange(lo[a], hi[a] + 1) for a in range(3)], indexing="ij"), -1).reshape(-1, 3)
    mid = (t.astype(np.float64) + 0.5) * size
    by = np.isfinite(cKDTree(X).query(mid, distance_upper_bound=far, workers=-1)[0])
    t, mid = t[by], mid[by]
    b = s * f.distance(mid)
    t = t[(b < radius + 0.9 * size) & (b > -reach - 0.9 * size)]
    loc = np.stack(np.meshgrid(*[np.arange(TILE)] * 3, indexing="ij"), -1).reshape(-1, 3)
    for k in range(0, len(t), 4096):
        part = t[k:k + 4096]
        v = (part[:, None] * SPAN + loc[None]).reshape(-1, 3)
        b, out = (x.reshape(len(part), -1) for x in closed(v * fine))
        for key, vals, was in zip(part, out, b, strict=True):
            if (vals != was).any():
                store.set_vertices(tuple(int(x) for x in key), (s * np.maximum(s * vals, -deep)).reshape(TILE, TILE, TILE))
    return store, "min" if s > 0 else "max"


def whole(i0: np.ndarray, base: np.ndarray, out: np.ndarray, cell: float, reach: float):
    """A store of the filtered field itself, going over to the field it came from at ``reach`` (joined by "set")."""
    fade = np.clip((reach - np.minimum(np.abs(base), np.abs(out))) / (2 * cell), 0.0, 1.0)
    st = to_band(i0, np.zeros_like(base), fade, cell, np.inf)
    vals = base + (out - base) * fade
    for key, t in st.tiles.items():
        a = np.array(key) * (len(t) - 1) - i0
        t[...] = vals[tuple(slice(a[k], a[k] + len(t)) for k in range(3))]
    return st
