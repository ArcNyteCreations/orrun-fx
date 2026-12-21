# SPDX-License-Identifier: GPL-3.0-or-later
"""UVs for field exports: the user's seams marked on the field, and the packing report (overlaps, fill).

Seams are polylines on the surface (drawn in the UV bench, or from a curve). Every quad-mesh edge that runs along a
seam within ``width`` becomes a seam edge of the unwrap (quadmesh.unwrap ``extra_seams``), so the charts split
there. ``report`` checks a packed layout: share of the surface that unwraps within the stretch limit, chart count,
fill of the unit square and the share of texels two charts both cover (must be 0). docs/UV_RETOPO.md.
"""

from __future__ import annotations

import numpy as np

from . import quadmesh as QM


def seam_edges(qm, lines: list, width: float) -> set:
    """Mesh edges along the seam polylines: both ends within ``width`` of the same polyline and the edge running
    along it (within 35 degrees)."""
    if not lines:
        return set()
    from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

    edges = set()
    for f in qm.F:
        k = f[f >= 0]
        for i in range(len(k)):
            edges.add(QM._ekey(int(k[i]), int(k[(i + 1) % len(k)])))
    E = np.array(sorted(edges), np.int64).reshape(-1, 2)
    out: set = set()
    for line in lines:
        L = np.asarray(line, np.float64).reshape(-1, 3)
        if len(L) < 2:
            continue
        # dense samples along the line, each with its direction
        seg = np.diff(L, axis=0)
        n = np.maximum(np.ceil(np.linalg.norm(seg, axis=1) / (0.25 * width)).astype(int), 1)
        S = np.concatenate([L[i] + np.linspace(0, 1, n[i], endpoint=False)[:, None] * seg[i] for i in range(len(seg))]
                           + [L[-1:]])  # fmt: skip
        D = np.concatenate([np.repeat(seg / np.maximum(np.linalg.norm(seg, axis=1), 1e-12)[:, None], n, 0),
                            seg[-1:] / max(np.linalg.norm(seg[-1]), 1e-12)])  # fmt: skip
        tree = cKDTree(S)
        da, ia = tree.query(qm.V[E[:, 0]])
        db, ib = tree.query(qm.V[E[:, 1]])
        ev = qm.V[E[:, 1]] - qm.V[E[:, 0]]
        ev /= np.maximum(np.linalg.norm(ev, axis=1), 1e-12)[:, None]
        along = np.abs(np.einsum("ij,ij->i", ev, D[ia])) > np.cos(np.radians(35))
        hit = (da < width) & (db < width) & along
        out |= {(int(a), int(b)) for a, b in E[hit]}
    return out


class _Mesh:
    def __init__(self, V, F, uv, chart):
        self.V, self.F, self.uv, self.chart = V, F, uv, chart


def from_geometry(g):
    """The quads, per-corner UVs and charts of a Field Quad Remesh's geometry (None without UVs)."""
    names = {a.name for a in g.attrib_info("vertex")}
    if "uv" not in names or g.count("prim") == 0:
        return None
    start = np.asarray(g.prim_start)
    vp = np.asarray(g.vertex_point)
    uv_v = np.asarray(g.attrib("vertex", "uv"))[:, :2]
    m = len(start) - 1
    F = np.full((m, 4), -1, np.int64)
    uv = np.zeros((m, 4, 2))
    for i in range(m):
        a, b = int(start[i]), int(start[i + 1])
        k = min(b - a, 4)
        F[i, :k] = vp[a : a + k]
        uv[i, :k] = uv_v[a : a + k]
    chart = np.asarray(g.attrib("prim", "chart")).reshape(-1).astype(np.int64)
    return _Mesh(np.asarray(g.P, np.float64), F, uv, chart)


def report(qm, res: int = 512) -> dict:
    """Packing check of a quad mesh's UVs: stretch share and chart count (quadmesh.uv_stretch), fill of the unit
    square and the share of covered texels covered by more than one chart."""
    if qm.uv is None:
        return {}
    out = dict(QM.uv_stretch(qm))
    owner = np.full((res, res), -1, np.int64)
    clash = np.zeros((res, res), bool)
    area = 0.0
    for fi, f in enumerate(qm.F):
        k = 4 if f[3] >= 0 else 3
        tris = [(0, 1, 2), (0, 2, 3)] if k == 4 else [(0, 1, 2)]
        for t in tris:
            a, b, c = (qm.uv[fi, j] for j in t)
            area += 0.5 * abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))
            _raster(owner, clash, a, b, c, int(qm.chart[fi]), res)
    cov = owner >= 0
    out["fill"] = float(area)
    out["overlap"] = float(clash.sum() / max(cov.sum(), 1))
    return out


def _raster(owner, clash, a, b, c, chart: int, res: int) -> None:
    """Mark texel centres strictly inside the triangle (shrunk by a quarter texel, so charts that only touch along
    an edge or share a seam's texels by rounding are not an overlap)."""
    P = np.array([a, b, c]) * res
    lo = np.floor(P.min(0)).astype(int)
    hi = np.ceil(P.max(0)).astype(int)
    lo, hi = np.clip(lo, 0, res - 1), np.clip(hi, 0, res - 1)
    if np.any(hi < lo):
        return
    xs, ys = np.meshgrid(np.arange(lo[0], hi[0] + 1) + 0.5, np.arange(lo[1], hi[1] + 1) + 0.5, indexing="ij")
    q = np.stack([xs.ravel(), ys.ravel()], 1)
    d = (P[1, 0] - P[0, 0]) * (P[2, 1] - P[0, 1]) - (P[2, 0] - P[0, 0]) * (P[1, 1] - P[0, 1])
    if abs(d) < 1e-12:
        return
    inside = np.ones(len(q), bool)
    for i in range(3):
        e0, e1 = P[i], P[(i + 1) % 3]
        n = np.array([e1[1] - e0[1], e0[0] - e1[0]]) * np.sign(-d)
        ln = np.linalg.norm(n)
        inside &= (q - e0) @ n / max(ln, 1e-12) > 0.25
    q = q[inside].astype(int)
    if not len(q):
        return
    cur = owner[q[:, 0], q[:, 1]]
    clash[q[:, 0], q[:, 1]] |= (cur >= 0) & (cur != chart)
    owner[q[:, 0], q[:, 1]] = chart
