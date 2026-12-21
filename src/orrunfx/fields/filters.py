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

Re-measuring uses surface points (each grid vertex near the surface moved onto it along the gradient) and a k-d
tree: sub-cell exact, unlike a voxel distance transform. ``measure`` reports volume, area and distance health
(|grad| spread in the band) for any field: the gate every new modifier is checked with.
"""

from __future__ import annotations

import numpy as np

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
