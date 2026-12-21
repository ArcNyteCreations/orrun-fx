# SPDX-License-Identifier: GPL-3.0-or-later
"""Welds on fields: finding the seam where two parts meet, process presets, spatter, spot welds and heat tint.

Data and sources: docs/WELDING.md (research 2026-12-21). Sourced: fillet throat = 0.707 x leg (TWI), AWS D1.1
convexity limits by face width, spot weld nugget >= 5 x t (I-CAR), globular spatter drops 1.5-3 x the wire
diameter (CWB), the stainless heat tint order with temperature (British Stainless Steel Association via
Wikipedia). Ripple pitch and height, TIG dab spacing, electrode indentation and the tint colours' RGB are NOT
sourced (no published measurements found): they are marked as estimates and are parameters.
"""

from __future__ import annotations

import numpy as np

# process presets: ripple pitch and height (m) are ESTIMATES (docs/WELDING.md gaps); spatter only on MIG and stick
PRESETS = {
    "mig": {"pitch": 0.0010, "ripple": 0.00015, "spatter": 40, "wire": 0.001, "convexity_share": 0.15},
    "tig": {"pitch": 0.0020, "ripple": 0.00025, "spatter": 0, "wire": 0.0, "convexity_share": 0.10},
    "stick": {"pitch": 0.0015, "ripple": 0.00030, "spatter": 80, "wire": 0.0032, "convexity_share": 0.20},
}
# heat tint on stainless, nearest the seam last (hottest): (temperature C, name, approximate sRGB 0..1 - ESTIMATE)
HEAT_TINT = (
    (290, "light yellow", (0.86, 0.74, 0.45)),
    (390, "brown", (0.55, 0.36, 0.20)),
    (450, "magenta", (0.50, 0.22, 0.42)),
    (540, "blue", (0.20, 0.30, 0.62)),
    (600, "dark blue", (0.12, 0.16, 0.36)),
)


def aws_convexity_limit(face_width: float) -> float:
    """AWS D1.1 maximum fillet weld convexity for a face width (both in metres): W <= 8 mm: 2 mm; < 25 mm: 3 mm;
    else 5 mm (via TWI Job Knowledge 068)."""
    w = face_width * 1000.0
    return (2.0 if w <= 8.0 else 3.0 if w < 25.0 else 5.0) / 1000.0


def nugget_diameter(t: float) -> float:
    """Minimum spot weld nugget diameter for single-sheet thickness t (I-CAR: 5 x t)."""
    return 5.0 * t


def find_seam(a, b, cell: float, near=None) -> np.ndarray:
    """The concave seam where parts ``a`` and ``b`` (FieldModels) meet: points on both surfaces in an inside
    corner, ordered into one line and resampled every ``cell``. ``near``: keep the line nearest this point when
    the parts meet along more than one. Raises ValueError when they don't meet."""
    from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

    alo, ahi = (np.asarray(v, np.float64) for v in a.bounds())
    blo, bhi = (np.asarray(v, np.float64) for v in b.bounds())
    lo, hi = np.maximum(alo, blo) - 2 * cell, np.minimum(ahi, bhi) + 2 * cell
    if np.any(hi <= lo):
        raise ValueError("the parts don't touch")
    n = np.ceil((hi - lo) / cell).astype(np.int64) + 1
    if int(np.prod(n)) > 8_000_000:
        raise ValueError("the parts overlap over too large a box for this seam cell: use a larger cell")
    axes = [lo[k] + np.arange(n[k]) * cell for k in range(3)]
    P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    da = a.distance(P)
    keep = np.abs(da) < 1.5 * cell
    P = P[keep]
    keep = np.abs(b.distance(P)) < 1.5 * cell
    Q = P[keep]
    if len(Q) == 0:
        raise ValueError("the parts' surfaces don't meet")
    for _ in range(8):  # alternate projections onto both surfaces: converges on their meeting line
        for f in (a, b):
            g = f.gradient(Q)
            gn = np.maximum(np.linalg.norm(g, axis=1), 1e-12)
            Q = Q - (f.distance(Q) / gn)[:, None] * (g / gn[:, None])
    ok = (np.abs(a.distance(Q)) < 0.1 * cell) & (np.abs(b.distance(Q)) < 0.1 * cell)
    Q = Q[ok]
    # an inside corner: stepping out along the bisector, the union's distance grows slower than on a flat face
    ga, gb = a.gradient(Q), b.gradient(Q)
    nb = ga + gb
    nb /= np.maximum(np.linalg.norm(nb, axis=1), 1e-12)[:, None]
    r = 2 * cell
    out = Q + r * nb
    u = np.minimum(a.distance(out), b.distance(out))
    Q = Q[(u < 0.85 * r) & (u > 0.2 * r)]
    if len(Q) < 2:
        raise ValueError("no inside corner where the parts meet (a weld needs a seam to sit in)")
    Q = Q[np.unique(np.round(Q / (0.5 * cell)), axis=0, return_index=True)[1]]  # one point per half cell
    # one line: walk nearest neighbours from the end of the principal axis
    tree = cKDTree(Q)
    c = Q.mean(0)
    axis = np.linalg.svd(Q - c, full_matrices=False)[2][0]
    lines = []
    left = np.ones(len(Q), bool)
    while left.any():
        idx = np.flatnonzero(left)
        start = idx[np.argmin((Q[idx] - c) @ axis)]
        chain = [start]
        left[start] = False
        cur = start
        while True:
            nb_i = [j for j in tree.query_ball_point(Q[cur], 3 * cell) if left[j]]
            if not nb_i:
                break
            j = min(nb_i, key=lambda k: np.linalg.norm(Q[k] - Q[cur]))
            chain.append(j)
            left[j] = False
            for k in tree.query_ball_point(Q[j], 0.75 * cell):  # points beside the line: absorbed
                left[k] = False
            cur = j
        if len(chain) >= 2:
            lines.append(Q[chain])
    if not lines:
        raise ValueError("the seam is too short")
    if near is not None:
        line = min(lines, key=lambda ln: float(np.linalg.norm(ln - np.asarray(near), axis=1).min()))
    else:
        line = max(lines, key=lambda ln: float(np.linalg.norm(np.diff(ln, axis=0), axis=1).sum()))
    return resample(_smooth(line), cell)


def _smooth(line: np.ndarray, passes: int = 3) -> np.ndarray:
    out = line.copy()
    for _ in range(passes):
        out[1:-1] = 0.25 * out[:-2] + 0.5 * out[1:-1] + 0.25 * out[2:]
    return out


def resample(line: np.ndarray, step: float) -> np.ndarray:
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    m = max(int(np.ceil(s[-1] / step)), 1)
    t = np.linspace(0.0, s[-1], m + 1)
    return np.stack([np.interp(t, s, line[:, k]) for k in range(3)], 1)


def spatter(seam: np.ndarray, union, count: int, wire: float, leg: float, seed: int = 0) -> list:
    """Spatter beads beside the seam: ``count`` drops of radius 0.75..1.5 x the wire diameter (globular transfer
    drops are 1.5-3 x the wire's diameter, CWB), landing up to 6 legs out, sitting half sunk on the surface.
    Returns scatter instances [x, y, z, radius, 0, 0, 0]."""
    if count <= 0 or len(seam) == 0:
        return []
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(seam), count)
    d = rng.normal(size=(count, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    P = seam[i] + d * (leg * rng.uniform(1.5, 6.0, count))[:, None]
    for _ in range(6):  # drop them onto the surface
        g = union.gradient(P)
        gn = np.maximum(np.linalg.norm(g, axis=1), 1e-12)
        P = P - (union.distance(P) / gn)[:, None] * (g / gn[:, None])
    r = 0.5 * wire * rng.uniform(1.5, 3.0, count)
    return [[*map(float, p), float(rr), 0.0, 0.0, 0.0] for p, rr in zip(P, r, strict=True)]


def heat_tint_layers(seam_feature: str, width: float, opacity: float = 0.85) -> list:
    """Paint fill layers for a stainless heat tint: one band per BSSA colour, coolest (widest) first, each masked by
    the seam's named edge feature reaching out a shrinking width (hotter nearer the seam)."""
    from splatchar.paint.colors import srgb_to_acescg

    out = []
    n = len(HEAT_TINT)
    for k, (temp, name, rgb) in enumerate(HEAT_TINT):
        w = width * (1.0 - 0.8 * k / max(n - 1, 1))
        lin = [float(v) for v in np.asarray(srgb_to_acescg(np.asarray(rgb, np.float64)), np.float64).reshape(-1)[:3]]
        out.append({"name": f"heat tint {temp} C {name}", "opacity": float(opacity),
                    "channels": {"albedo": {"value": lin}, "metal": {"value": 1.0},
                                 "roughness": {"value": 0.35 + 0.05 * k}},
                    "masks": [{"kind": "feature", "params": {"name": seam_feature, "width": float(w)}}]})  # fmt: skip
    return out
