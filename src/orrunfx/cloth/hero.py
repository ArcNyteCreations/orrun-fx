# SPDX-License-Identifier: GPL-3.0-or-later
"""Hero-shot cloth: a garment's simulated sheet turned into what a close-up camera needs.

The solvers simulate cloth as a thin sheet. For a close-up this module builds, from any frame of it:

* a **thick shell** (``hero_shell``): the sheet pushed out and in by half its render thickness, closed
  along every edge. Free edges (hems, cuffs, necklines) get a **rolled hem**, a half-round edge; sewn
  edges a flat wall, with a **seam ridge** where the seam allowance stands up under the cloth.
  It carries **pattern UVs** (``st``): each panel's flat pattern at one shared texel density, one UDIM
  tile per panel (tile ``1001 + panel index``), so fabric weaves and prints line up across seams.
* **surfels** (``hero_surfels``): 2D Gaussian discs lying in the shell's outer face, bound to the cloth
  (triangle + barycentric weights) so they ride on every frame, for the splat renderer's fabric look
  (sheen, fuzz, weave).

The shell never leaves the room the simulation kept for the cloth: half its thickness is at most the
fabric's ``thickness / 2`` plus the garment's ``contact_offset``, so a hero shell does not cut into the
body or the layer under it. A fabric's ``render_thickness`` (``SheetMaterial``, render only) asks for
a thicker or thinner look within that room; the collision ``thickness`` is unchanged.

Pure numpy, no Qt and no USD: ``core.cache`` writes the results.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.limits import index32

UDIM_START = 1001
HEM_SEGMENTS = 4  # steps round a rolled hem's half circle
RIDGE = 0.6  # a seam ridge stands this share of the shell's half thickness proud of the outer face


# -- thickness ------------------------------------------------------------------------------
def half_thickness(g) -> np.ndarray:
    """(panels,) half the render thickness of each panel's shell [m], within the simulated room."""
    from . import materials as mats

    room_extra = max(float(getattr(g, "contact_offset", 0.0) or 0.0), 0.0)
    out = []
    for p in g.panels:
        m = mats.sheet(p.material)
        want = float(getattr(m, "render_thickness", 0.0) or 0.0) or m.thickness
        out.append(min(0.5 * want, 0.5 * m.thickness + room_extra))
    return np.asarray(out, float)


# -- geometry helpers -----------------------------------------------------------------------
def vertex_normals(x: np.ndarray, tris: np.ndarray) -> np.ndarray:
    fn = np.cross(x[tris[:, 1]] - x[tris[:, 0]], x[tris[:, 2]] - x[tris[:, 0]])
    n = np.zeros_like(x)
    for k in range(3):
        np.add.at(n, tris[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.where(ln > 1e-20, ln, 1.0)


def _sewn_normals(n: np.ndarray, pairs: np.ndarray, x: np.ndarray | None = None, reach: float = 0.005) -> np.ndarray:
    """Seam partners that have closed (within ``reach``) share one normal, so the two panels' shells meet
    along the seam. Partners still apart (before sewing) keep their own."""
    if not len(pairs):
        return n
    if x is not None:
        pairs = pairs[np.linalg.norm(x[pairs[:, 0]] - x[pairs[:, 1]], axis=1) < reach]
    n = n.copy()
    for _ in range(2):  # twice: a point on two seams (a corner) settles to all its partners
        s = n[pairs[:, 0]] + n[pairs[:, 1]]
        ln = np.linalg.norm(s, axis=1, keepdims=True)
        ok = ln[:, 0] > 0.2  # folded flat against each other (opposite normals): leave them be
        s = s[ok] / ln[ok]
        n[pairs[ok, 0]] = s
        n[pairs[ok, 1]] = s
    return n


def boundary_edges(tris: np.ndarray) -> np.ndarray:
    """(E, 2) edges used by one triangle only, in that triangle's winding."""
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    key = np.sort(e, axis=1)
    _, inv, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return e[counts[inv.ravel()] == 1]


def pattern_uvs(gm, panels) -> np.ndarray:
    """(N, 2) UV per cloth point: its panel's flat pattern at one texel density for the whole garment
    (the widest panel fills a tile), in UDIM tile ``1001 + panel index`` (ten tiles to a row)."""
    rest = np.asarray(gm.rest, float)
    vp = np.asarray(gm.vertex_panel)
    span = 1e-9
    los = []
    for i in range(len(panels)):
        r = rest[vp == i]
        lo = r.min(0) if len(r) else np.zeros(2)
        los.append(lo)
        if len(r):
            span = max(span, float((r.max(0) - lo).max()))
    st = np.zeros_like(rest)
    for i, lo in enumerate(los):
        m = vp == i
        tile = np.array([i % 10, i // 10], float)
        st[m] = tile + 0.002 + (rest[m] - lo) / span * 0.996  # a hair inside the tile
    return st


# -- the thick shell ------------------------------------------------------------------------
@dataclass
class Shell:
    """A closed shell around the cloth: triangles (outer face, inner face, edge walls), a UV and a panel
    per point, and which faces are outer (1), inner (-1) or edge (0)."""

    points: np.ndarray  # (P, 3) f8
    triangles: np.ndarray  # (T, 3) i4
    st: np.ndarray  # (P, 2) pattern UVs (UDIM)
    panel: np.ndarray  # (T,) panel index per triangle
    side: np.ndarray  # (T,) +1 outer, -1 inner, 0 edge
    half: np.ndarray  # (N,) half thickness used at each cloth point


def hero_shell(g, gm, x: np.ndarray, hem_segments: int = HEM_SEGMENTS, ridge: float = RIDGE,
               thickness: float | None = None, offset: float = 0.0, puff: np.ndarray | None = None) -> Shell:  # fmt: skip
    """The thick shell of garment ``g`` (meshed as ``gm``) on cloth positions ``x`` (one frame). ``thickness`` [m] instead of
    the fabric's own, as asked for, room or no room; ``offset`` moves it across the sheet: -1 all inside, 1 all outside.
    ``puff`` [m] stands each point's outer face up further (quilting)."""
    x = np.asarray(x, float)
    tris = np.asarray(gm.triangles, np.int64)
    n_pts = len(x)
    vp = np.asarray(gm.vertex_panel)
    pairs = np.asarray(gm.seam_pairs, np.int64).reshape(-1, 2)
    half_p = half_thickness(g)
    room = np.array([_room(g, p) for p in g.panels])
    if thickness is not None:
        half_p = np.full(len(g.panels), 0.5 * float(thickness))
        room = half_p * (1.0 + ridge)
    h = half_p[vp]
    n = _sewn_normals(vertex_normals(x, tris), pairs, x)
    sewn = np.zeros(n_pts, bool)
    if len(pairs):
        sewn[pairs.ravel()] = True
    lift = h.copy()
    if ridge > 0 and len(pairs):  # the seam allowance stands the cloth up a little along the seam
        lift[sewn] = np.minimum(h[sewn] * (1.0 + ridge), room[vp][sewn])
    if puff is not None:
        lift = lift + puff
    if offset:
        x = x + n * (float(offset) * h)[:, None]
    outer = x + n * lift[:, None]
    inner = x - n * h[:, None]
    uv = pattern_uvs(gm, g.panels)
    pts = [outer, inner]
    sts = [uv, uv]
    faces = [tris, tris[:, ::-1] + n_pts]
    fpanel = [vp[tris[:, 0]], vp[tris[:, 0]]]
    side = [np.ones(len(tris), np.int8), -np.ones(len(tris), np.int8)]
    # edge walls: a rolled half-round at free points (hems), a flat wall at sewn ones. Each edge point gets
    # one ring of k + 1 points from the outer to the inner face, shared by both edges that meet there
    k = max(1, int(hem_segments))
    edges = boundary_edges(tris)
    out_dir = np.zeros_like(x)
    for a, b in edges:  # out of the cloth, in its plane: away from the triangle the edge belongs to
        d = np.cross(x[b] - x[a], n[a] + n[b])
        ln = np.linalg.norm(d)
        if ln > 1e-20:
            out_dir[a] += d / ln
            out_dir[b] += d / ln
    ends = np.unique(edges.ravel()) if len(edges) else np.zeros(0, np.int64)
    ring_of = {}
    base = 2 * n_pts
    rings = []
    th = np.pi * np.arange(k + 1) / k  # 0 = outer face, pi = inner face
    for v in ends:
        od = out_dir[v]
        od = od - n[v] * float(od @ n[v])
        ln = np.linalg.norm(od)
        od = od / ln if ln > 1e-20 else np.zeros(3)
        c = x[v] + n[v] * 0.5 * (lift[v] - h[v])
        r = 0.5 * (lift[v] + h[v])
        if sewn[v]:  # flat: straight from outer to inner
            ring = outer[v][None] + (inner[v] - outer[v])[None] * (np.arange(k + 1) / k)[:, None]
        else:
            ring = c + n[v] * (r * np.cos(th))[:, None] + od * (r * np.sin(th))[:, None]
        ring[0], ring[-1] = outer[v], inner[v]
        ring_of[int(v)] = base + len(rings) * (k + 1)
        rings.append(ring)
    if rings:
        pts.append(np.concatenate(rings))
        sts.append(np.repeat(uv[ends], k + 1, axis=0))
        q = []
        def at(v, j):  # ring point j of edge point v; its ends are the outer and inner face's own points
            return int(v) if j == 0 else (n_pts + int(v) if j == k else ring_of[int(v)] + j)

        for a, b in edges:
            for j in range(k):
                q += [(at(a, j), at(b, j + 1), at(b, j)), (at(a, j), at(a, j + 1), at(b, j + 1))]  # outward
        q = np.array(q, np.int64)
        faces.append(q)
        fpanel.append(np.repeat(vp[edges[:, 0]], 2 * k))
        side.append(np.zeros(len(q), np.int8))
    return Shell(np.concatenate(pts), index32(np.concatenate(faces), "shell faces"), np.concatenate(sts),
                 np.concatenate(fpanel).astype(np.int32), np.concatenate(side), h)  # fmt: skip


def _room(g, p) -> float:
    from . import materials as mats

    return 0.5 * mats.sheet(p.material).thickness + max(float(getattr(g, "contact_offset", 0.0) or 0.0), 0.0)


# -- surfels -------------------------------------------------------------------------------
@dataclass
class SurfelBinding:
    """Surfels placed once on the flat pattern; ``frame`` reads them off any cloth frame."""

    tri: np.ndarray  # (S,) triangle per surfel
    bary: np.ndarray  # (S, 3)
    sigma: np.ndarray  # (S,) disc standard deviation [m] (3 sigma stays inside the cloth at edges)
    albedo: np.ndarray  # (S, 3) linear Rec.709
    roughness: np.ndarray  # (S,)
    material: np.ndarray  # (S,) index into ``materials``
    shell: np.ndarray  # (S,) 1 outer face of a thick shell, 0 two-sided fuzz (no thickness)
    materials: list[str]  # the garment's fabrics, in order (orrun:material indexes this)
    tris: np.ndarray  # (T, 3) the cloth's triangles
    pairs: np.ndarray  # seam pairs (for shared normals)
    half: np.ndarray  # (N,) half thickness at each cloth point
    rest_u: np.ndarray  # (T, 2) per triangle: barycentric gradient of pattern u (the weft direction)

    def frame(self, x: np.ndarray) -> dict:
        """Surfels on cloth positions ``x``: position, wxyz rotation (+z = outward normal, +x along the
        weft), scales (sx, sy, 0), opacity, albedo, roughness, material, shell."""
        x = np.asarray(x, float)
        n = _sewn_normals(vertex_normals(x, self.tris), self.pairs, x)
        corner = self.tris[self.tri]
        w = self.bary[:, :, None]
        p = (x[corner] * w).sum(1)
        nn = (n[corner] * w).sum(1)
        nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-20)
        h = (self.half[corner] * self.bary).sum(1)
        pos = p + nn * (h * (self.shell > 0))[:, None]
        # the weft: d(position)/du on this triangle, from the pattern
        gu = self.rest_u[self.tri]  # (S, 2): du/d(bary1), du/d(bary2) inverse terms
        e1 = x[corner[:, 1]] - x[corner[:, 0]]
        e2 = x[corner[:, 2]] - x[corner[:, 0]]
        tx = e1 * gu[:, :1] + e2 * gu[:, 1:]
        tx -= nn * (tx * nn).sum(1, keepdims=True)
        bad = np.linalg.norm(tx, axis=1) < 1e-12
        tx[bad] = np.cross(nn[bad], [0.0, 0.0, 1.0]) + 1e-9
        tx /= np.linalg.norm(tx, axis=1, keepdims=True)
        ty = np.cross(nn, tx)
        rot = _quat_from_frames(tx, ty, nn)
        s = self.sigma
        return {"position": pos.astype(np.float32), "rotation": rot.astype(np.float32),
                "scale": np.stack([s, s, np.zeros_like(s)], 1).astype(np.float32),
                "opacity": np.ones(len(s), np.float32), "albedo": self.albedo.astype(np.float32),
                "roughness": self.roughness.astype(np.float32), "material": self.material.astype(np.int32),
                "shell": self.shell.astype(np.int32)}  # fmt: skip


def hero_surfels(g, gm, spacing: float | None = None, seed: int = 0) -> SurfelBinding:
    """Surfels for garment ``g`` meshed as ``gm``, about ``spacing`` apart on the cloth (default: a third
    of the garment's mesh resolution), each a disc lying in the outer face."""
    from ..look import material as look_material
    from . import materials as mats

    rest = np.asarray(gm.rest, float)
    tris = np.asarray(gm.triangles, np.int64)
    spacing = float(spacing or max(g.resolution / 3.0, 1e-4))
    rng = np.random.default_rng(seed)
    a = rest[tris[:, 1]] - rest[tris[:, 0]]
    b = rest[tris[:, 2]] - rest[tris[:, 0]]
    area = 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    # stratified: each triangle gets its area's worth of surfels, the fraction drawn at random
    want = area / (spacing * spacing * np.sqrt(3) / 2)
    count = np.floor(want).astype(int) + (rng.random(len(tris)) < (want - np.floor(want)))
    tri = np.repeat(np.arange(len(tris)), count)
    r1, r2 = rng.random(len(tri)), rng.random(len(tri))
    flip = r1 + r2 > 1
    r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
    bary = np.stack([1 - r1 - r2, r1, r2], 1)
    # 3 sigma never crosses the cloth's edge (a seam or a hem): sigma shrinks near it
    sigma0 = 0.55 * spacing
    edges = boundary_edges(tris)
    uvp = (rest[tris[tri]] * bary[:, :, None]).sum(1)
    d = _dist_to_segments(uvp, rest[edges[:, 0]], rest[edges[:, 1]]) if len(edges) else np.full(len(tri), np.inf)
    sigma = np.minimum(sigma0, np.maximum(d, 1e-5) / 3.0)
    # fabrics: one entry per distinct material, in panel order
    names: list[str] = []
    for p in g.panels:
        if p.material not in names:
            names.append(p.material)
    tri_panel = np.asarray(gm.tri_panel)[tri]
    mat_of_panel = np.array([names.index(p.material) for p in g.panels])
    material = mat_of_panel[tri_panel]
    looks = []
    for nm in names:
        lk = look_material(getattr(mats.sheet(nm), "look", "") or nm)
        looks.append((lk.base_color, lk.roughness))
    albedo = np.array([looks[m][0] for m in material], float).reshape(-1, 3)
    rough = np.array([looks[m][1] for m in material], float)
    half = half_thickness(g)[np.asarray(gm.vertex_panel)]
    shell = (half[tris[tri]].max(1) > 0).astype(np.int8)
    # gradient of pattern u in barycentric terms, per triangle, so a frame's weft follows the pattern
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    det = np.where(np.abs(det) > 1e-20, det, 1e-20)
    rest_u = np.stack([b[:, 1] / det, -a[:, 1] / det], 1)  # d(bary1, bary2)/du
    pairs = np.asarray(gm.seam_pairs, np.int64).reshape(-1, 2)
    return SurfelBinding(tri, bary, sigma, albedo, rough, material, shell, names, tris, pairs, half, rest_u)


def _dist_to_segments(p: np.ndarray, a: np.ndarray, b: np.ndarray, chunk: int = 4096) -> np.ndarray:
    out = np.empty(len(p))
    ab = b - a
    ll = np.maximum((ab * ab).sum(1), 1e-30)
    for s in range(0, len(p), chunk):
        q = p[s : s + chunk, None, :]
        t = np.clip(((q - a) * ab).sum(2) / ll, 0, 1)
        d = np.linalg.norm(q - (a + t[:, :, None] * ab), axis=2)
        out[s : s + chunk] = d.min(1)
    return out


def _quat_from_frames(tx: np.ndarray, ty: np.ndarray, tz: np.ndarray) -> np.ndarray:
    """(S, 4) wxyz quaternions of rotation matrices with columns tx, ty, tz (Shepperd: stable at 180 deg)."""
    m = np.stack([tx, ty, tz], 2)
    m00, m11, m22 = m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]
    tr = m00 + m11 + m22
    q = np.zeros((len(m), 4))
    which = np.argmax(np.stack([tr, m00, m11, m22], 1), 1)
    for k in range(4):
        i = which == k
        if not i.any():
            continue
        r = m[i]
        if k == 0:
            s = np.sqrt(1 + tr[i]) * 2
            q[i] = np.stack([0.25 * s, (r[:, 2, 1] - r[:, 1, 2]) / s, (r[:, 0, 2] - r[:, 2, 0]) / s,
                             (r[:, 1, 0] - r[:, 0, 1]) / s], 1)  # fmt: skip
        elif k == 1:
            s = np.sqrt(1 + r[:, 0, 0] - r[:, 1, 1] - r[:, 2, 2]) * 2
            q[i] = np.stack([(r[:, 2, 1] - r[:, 1, 2]) / s, 0.25 * s, (r[:, 0, 1] + r[:, 1, 0]) / s,
                             (r[:, 0, 2] + r[:, 2, 0]) / s], 1)  # fmt: skip
        elif k == 2:
            s = np.sqrt(1 + r[:, 1, 1] - r[:, 0, 0] - r[:, 2, 2]) * 2
            q[i] = np.stack([(r[:, 0, 2] - r[:, 2, 0]) / s, (r[:, 0, 1] + r[:, 1, 0]) / s, 0.25 * s,
                             (r[:, 1, 2] + r[:, 2, 1]) / s], 1)  # fmt: skip
        else:
            s = np.sqrt(1 + r[:, 2, 2] - r[:, 0, 0] - r[:, 1, 1]) * 2
            q[i] = np.stack([(r[:, 1, 0] - r[:, 0, 1]) / s, (r[:, 0, 2] + r[:, 2, 0]) / s,
                             (r[:, 1, 2] + r[:, 2, 1]) / s, 0.25 * s], 1)  # fmt: skip
    return q / np.linalg.norm(q, axis=1, keepdims=True)
