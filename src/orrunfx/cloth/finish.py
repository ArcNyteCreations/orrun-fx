# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloth as a final render draws it: seams closed, smoothed, with a real thickness, and its stitches as thread.

The solvers move a thin, fairly coarse sheet. ``finished`` turns one frame of it into the mesh a render draws, with
Blender's words for the settings (they are fields of a Garment or Strap):

* ``subdivisions``: smoothing steps (Subdivision Surface, Levels Render). Seams are welded first, so cloth runs smoothly
  across a flat-felled seam and has no open slit; hems keep their line.
* ``solidify``, ``solid_thickness`` (0: the fabric's own), ``solid_offset`` (-1 inward, 0 both ways, 1 outward) and
  ``solid_rim``: the Solidify modifier, with rolled hems and seam ridges (cloth/hero.py).
* ``render_stitches``: the thread of every stitched seam, as fine tubes.

What does not change between frames is worked out once per garment (``Finish``). Pure numpy and scipy.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from scipy import sparse

from . import mail, trimmings
from .materials import sheet as sheet_of
from .hero import boundary_edges, half_thickness, hero_shell, vertex_normals

MOST_SUBDIVISIONS = 4
CLOSE = 0.012  # seam points further apart than this are left open (a seam still being sewn, a rip) [m]
THREAD_SIDES = 6


def loop_step(tris: np.ndarray, n: int, crease: np.ndarray) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    """One Loop subdivision step: the matrix taking ``n`` points to the finer ones, the finer triangles, and the edges
    (E, 2) whose middles are the new points. ``crease`` points (hems, corners) follow their border alone."""
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    edges, inv, uses = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    ne, nt = len(edges), len(tris)
    # each new edge point: 3/8 of its ends, 1/8 of the two points opposite (the middle, on a border)
    border = uses == 1
    opposite = np.concatenate([tris[:, 2], tris[:, 0], tris[:, 1]])
    inner = uses[inv] == 2
    rows = [np.arange(ne), np.arange(ne), inv[inner]]
    cols = [edges[:, 0], edges[:, 1], opposite[inner]]
    end = np.where(uses == 2, 0.375, 0.5)
    vals = [end, end, np.full(int(inner.sum()), 0.125)]
    odd = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ne, n))
    # the old points: pulled towards their neighbours; along a border only towards the border's
    ij = np.concatenate([edges, edges[:, ::-1]])
    ring = sparse.csr_matrix((np.ones(len(ij)), (ij[:, 0], ij[:, 1])), shape=(n, n))
    k = np.maximum(np.asarray(ring.sum(axis=1)).ravel(), 1.0)
    beta = np.where(k == 3, 3.0 / 16.0, 3.0 / (8.0 * k))
    be = edges[border]
    bij = np.concatenate([be, be[:, ::-1]])
    along = sparse.csr_matrix((np.ones(len(bij)), (bij[:, 0], bij[:, 1])), shape=(n, n))
    kb = np.asarray(along.sum(axis=1)).ravel()
    odd_edge = np.zeros(n, bool)  # a point on an edge of three sheets, or a corner, stays where it is
    odd_edge[edges[uses > 2].ravel()] = True
    fixed = odd_edge | crease | ((kb > 0) & (kb != 2))
    on_border = (kb == 2) & ~fixed
    free = (kb == 0) & ~fixed
    even = sparse.diags(np.where(free, 1.0 - k * beta, 0.0)) + sparse.diags(np.where(free, beta, 0.0)) @ ring
    even = even + sparse.diags(np.where(on_border, 0.75, 0.0)) + sparse.diags(np.where(on_border, 0.125, 0.0)) @ along
    even = even + sparse.diags(np.where(fixed, 1.0, 0.0))
    ab, bc, ca = (n + inv[i * nt:(i + 1) * nt] for i in range(3))
    a, b, c = tris.T
    fine = np.stack([np.stack(t, axis=1) for t in ((a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca))], axis=1).reshape(-1, 3)
    return sparse.vstack([sparse.csr_matrix(even), odd]).tocsr(), fine, edges


@dataclass
class Finish:
    """One garment's finishing: ``weld`` (N,) the welded point of each cloth point, ``smooth`` the matrix from welded points
    to the fine welded ones, and the fine mesh cut open again along its seams, panel by panel."""

    weld: np.ndarray
    share: np.ndarray  # how many cloth points each welded one stands for
    smooth: sparse.csr_matrix
    of: np.ndarray  # (F,) fine point -> fine welded point
    mesh: SimpleNamespace  # triangles, vertex_panel, rest, seam_pairs, tri_panel: what hero_shell reads
    pairs: np.ndarray

    def points(self, x: np.ndarray) -> np.ndarray:
        """The fine sheet of cloth positions ``x``: (F, 3)."""
        x = np.asarray(x, float)
        w = np.zeros((len(self.share), 3))
        np.add.at(w, self.weld, x)
        w /= self.share[:, None]
        # smoothing draws curved cloth in, onto the body under it: aim past the solver's points so it lands on them again
        ends = self.smooth[:len(w)]
        aim = w.copy()
        for _ in range(3):
            aim += w - ends @ aim
        return (self.smooth @ aim)[self.of]

    def open_at(self, x: np.ndarray) -> bool:
        """Whether a seam still stands open in this frame (it is then drawn as it is, not welded shut)."""
        if not len(self.pairs):
            return False
        d = np.linalg.norm(np.asarray(x)[self.pairs[:, 0]] - np.asarray(x)[self.pairs[:, 1]], axis=1)
        return bool(d.max() > CLOSE)


def _with_middles(e: np.ndarray, code: np.ndarray, m: int) -> np.ndarray:
    """A run of points along a panel's edge, with the new point in the middle of each step (``code``: the edges, in order)."""
    lo, hi = np.minimum(e[:-1], e[1:]), np.maximum(e[:-1], e[1:])
    out = np.empty(2 * len(e) - 1, np.int64)
    out[::2], out[1::2] = e, m + np.searchsorted(code, lo * m + hi)
    return out


def _welded(n: int, pairs: np.ndarray) -> np.ndarray:
    if not len(pairs):
        return np.arange(n)
    g = sparse.csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return sparse.csgraph.connected_components(g, directed=False)[1]


def finish_of(gm, levels: int, weld: bool = True) -> Finish:
    """``gm``: a garment's mesh (pattern.build_garment)."""
    tris = np.asarray(gm.triangles, np.int64)
    n = len(gm.positions)
    pairs = np.asarray(gm.seam_pairs, np.int64).reshape(-1, 2)
    label = _welded(n, pairs if weld else pairs[:0])
    nw = int(label.max()) + 1
    wt = label[tris]
    keep = (wt[:, 0] != wt[:, 1]) & (wt[:, 1] != wt[:, 2]) & (wt[:, 0] != wt[:, 2])
    tris, wt, tp = tris[keep], wt[keep], np.asarray(gm.tri_panel)[keep]
    # corners of a hem stay corners: border points whose pattern turns sharply there, unless sewn to the next panel's
    crease, share = np.zeros(nw, bool), np.bincount(label, minlength=nw).astype(float)
    borders = [[np.asarray(e, np.int64) for e in panel] for panel in gm.panel_edges]
    for panel in borders:
        for a, b in zip(panel, [*panel[1:], *panel[:1]], strict=True):
            if len(a) > 1 and len(b) > 1 and a[-1] == b[0]:
                d0, d1 = (np.asarray(gm.rest, float)[e[i]] - np.asarray(gm.rest, float)[e[j]] for e, i, j in ((a, -1, -2), (b, 1, 0)))
                if share[label[a[-1]]] == 1 and float(d0 @ d1) < 0.8 * np.linalg.norm(d0) * np.linalg.norm(d1):
                    crease[label[a[-1]]] = True
    start = np.asarray(gm.positions, float)
    smooth = sparse.identity(nw, format="csr")
    # the open mesh is refined in step with the welded one: same triangles in the same order, its own points
    uv, vp = np.asarray(gm.rest, float), np.asarray(gm.vertex_panel)
    of = label
    at = wt
    m = n
    for _ in range(levels):
        s, at_fine, _ = loop_step(at, smooth.shape[0], crease)
        smooth = (s @ smooth).tocsr()
        crease = np.concatenate([crease, np.zeros(s.shape[0] - len(crease), bool)])
        e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
        edges, inv = np.unique(e, axis=0, return_inverse=True)
        inv = inv.ravel()
        nt = len(tris)
        ab, bc, ca = (m + inv[i * nt:(i + 1) * nt] for i in range(3))
        a, b, c = tris.T
        fine = np.stack([np.stack(t, axis=1) for t in ((a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca))], axis=1).reshape(-1, 3)
        uv = np.concatenate([uv, 0.5 * (uv[edges[:, 0]] + uv[edges[:, 1]])])
        start = np.concatenate([start, 0.5 * (start[edges[:, 0]] + start[edges[:, 1]])])
        code = edges[:, 0] * m + edges[:, 1]
        borders = [[_with_middles(e, code, m) for e in panel] for panel in borders]
        vp = np.concatenate([vp, vp[edges[:, 0]]])
        m += len(edges)
        grown = np.zeros(m, np.int64)
        grown[fine.ravel()] = at_fine.ravel()
        of, tris, at, tp = grown, fine, at_fine, np.repeat(tp, 4)
    # fine points that stand on the same welded point lie along a seam
    order = np.argsort(of, kind="stable")
    same = of[order][1:] == of[order][:-1]
    seam = np.column_stack([order[:-1][same], order[1:][same]])
    used = np.zeros(m, bool)
    used[tris.ravel()] = True
    seam = seam[used[seam].all(axis=1)] if len(seam) else seam.reshape(-1, 2)
    mesh = SimpleNamespace(triangles=tris, vertex_panel=vp, rest=uv, seam_pairs=seam, tri_panel=tp, positions=start, panel_edges=borders)
    return Finish(label, share, smooth, of, mesh, pairs)


@lru_cache(maxsize=24)
def _cached(key: str, levels: int, weld: bool) -> Finish:
    from ..scene.scene import garment_from_dict
    from .pattern import build_garment

    g = garment_from_dict(json.loads(key))
    return finish_of(build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners), levels, weld)


@lru_cache(maxsize=24)
def _trims(key: str, levels: int, weld: bool):
    from ..scene.scene import garment_from_dict
    from .stitching import garment_trims, has_trims

    g = garment_from_dict(json.loads(key))
    return garment_trims(g, _cached(key, levels, weld).mesh) if has_trims(g) else None


@dataclass
class Drawn:
    """A garment as a render draws it."""

    points: np.ndarray
    triangles: np.ndarray
    panel: np.ndarray  # (T,) panel of each triangle
    uv: np.ndarray  # (P, 2) pattern coordinates [m]
    threads: list  # [(points, triangles, linear rgb)]
    fasteners: list  # [(points, triangles, linear rgb, metal or other look)]
    trims: list = field(default_factory=list)  # bound edges and zippers: [(name, points, triangles, material)]
    rings: list = field(default_factory=list)  # mail: [(name, one ring's points, its triangles, metal, (k, 3, 4) one matrix for each ring)]


def _look_free(g) -> dict:
    """What the finishing depends on: the pattern, not how thick it is drawn."""
    return {**asdict(g), "name": "", "solid_thickness": 0.0, "solid_offset": 0.0, "solidify": True, "solid_rim": True, "render_stitches": True,
            "quilt": None, "bindings": [], "closures": [], "rings": None}  # fmt: skip


def _nearest(p: np.ndarray, x: np.ndarray, tris: np.ndarray, far: float) -> tuple[np.ndarray, np.ndarray]:
    """For points ``p``: how far in front of the sheet ``x`` each is (behind: negative), and that sheet's normal there. NaN where the sheet
    is further than ``far`` away, or ends beside the point rather than covering it."""
    from scipy.spatial import KDTree

    a, b, c = (x[tris[:, i]] for i in range(3))
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-18)
    reach = float(np.linalg.norm(np.stack([a, b, c]) - (a + b + c) / 3, axis=2).max()) + far
    front, at = np.full(len(p), np.nan), np.zeros((len(p), 3))
    k = min(24, len(tris))
    d, near = KDTree((a + b + c) / 3).query(p, k=k, distance_upper_bound=reach)
    best = np.full(len(p), np.inf)
    for j in range(k):
        i = np.flatnonzero(np.isfinite(d.reshape(len(p), -1)[:, j]))
        t = near.reshape(len(p), -1)[i, j]
        h = ((p[i] - a[t]) * n[t]).sum(1)
        q = p[i] - h[:, None] * n[t]
        inside = np.min([(np.cross(v - u, q - u) * n[t]).sum(1) / np.maximum(((v - u) ** 2).sum(1), 1e-18) for u, v in ((a[t], b[t]), (b[t], c[t]), (c[t], a[t]))], axis=0)
        ok = (inside > -0.02) & (np.abs(h) < np.minimum(best[i], far))
        front[i[ok]], at[i[ok]], best[i[ok]] = h[ok], n[t[ok]], np.abs(h[ok])
    return front, at


ROOM = 0.0005  # drawn layers lie at least this far apart [m]


def _beneath(f: Finish, g, x: np.ndarray, sheet: np.ndarray, over) -> np.ndarray:
    """The fine ``sheet`` moved to stay under the garments worn over it. Solvers keep thin sheets apart; drawn, each has its thickness and
    is smoothed on its own, and the lower one would come through in spots."""
    half = float(half_thickness(g).max()) if not g.solid_thickness else 0.5 * g.solid_thickness
    for g2, x2 in over:
        f2 = _cached(json.dumps(_look_free(g2), sort_keys=True, default=list), int(min(max(g2.subdivisions, 0), MOST_SUBDIVISIONS)), True)
        need = half + (float(half_thickness(g2).max()) if not g2.solid_thickness else 0.5 * g2.solid_thickness) + ROOM
        fine, tris = f2.points(x2), f2.mesh.triangles
        near = np.flatnonzero(((sheet > fine.min(0) - need) & (sheet < fine.max(0) + need)).all(1))
        if not len(near):
            continue
        front, n = _nearest(sheet[near], fine, tris, 3.0 * need)
        # which side it is on is what the solver says: smoothing may have taken it across already
        side = np.sign(np.nan_to_num(front))
        i = np.flatnonzero(np.abs(front) < need)
        if not len(i):
            continue
        coarse = _cached(json.dumps(_look_free(g2), sort_keys=True, default=list), 0, True)
        plain = _cached(json.dumps(_look_free(g), sort_keys=True, default=list), 0, True)
        lies, m = _nearest(plain.points(x), coarse.points(x2), coarse.mesh.triangles, 0.03)
        given = np.flatnonzero(np.isfinite(lies))
        if len(given):
            from scipy.spatial import KDTree

            d, k = KDTree(plain.points(x)[given]).query(sheet[near[i]])
            k = given[k]
            same = np.sign((m[k] * n[i]).sum(1))
            known = (d < 0.05) & (same != 0)
            side[i[known]] = (np.sign(lies[k]) * same)[known]
        by = side[i] * need - front[i]
        by = np.where(by * side[i] > 0, by, 0.0)
        sheet = sheet.copy()
        sheet[near[i]] += by[:, None] * n[i]
    # points that stand on one another along a seam stay together
    count = np.bincount(f.of, minlength=f.smooth.shape[0]).astype(float)
    mean = np.zeros((f.smooth.shape[0], 3))
    np.add.at(mean, f.of, sheet)
    return (mean / np.maximum(count, 1.0)[:, None])[f.of]


def _pressed(g, sheet: np.ndarray, up: np.ndarray, over) -> np.ndarray:
    """How far quilting still puffs ``up`` under the garments worn over it: no further than there is room."""
    half = float(half_thickness(g).max()) if not g.solid_thickness else 0.5 * g.solid_thickness
    for g2, x2 in over:
        f2 = _cached(json.dumps(_look_free(g2), sort_keys=True, default=list), int(min(max(g2.subdivisions, 0), MOST_SUBDIVISIONS)), True)
        need = half + (float(half_thickness(g2).max()) if not g2.solid_thickness else 0.5 * g2.solid_thickness) + 2 * ROOM
        fine, far = f2.points(x2), need + float(up.max())
        near = np.flatnonzero((up > 0) & ((sheet > fine.min(0) - far) & (sheet < fine.max(0) + far)).all(1))
        if len(near):
            front = np.abs(_nearest(sheet[near], fine, f2.mesh.triangles, far)[0])
            up = up.copy()
            up[near] = np.minimum(up[near], np.where(np.isfinite(front), np.maximum(front - need, 0.0), np.inf))
    return up


def finished(g, x: np.ndarray, over=()) -> Drawn:
    """Garment ``g`` on cloth positions ``x`` (one frame), as a render draws it. ``over``: the garments worn over it, each with its positions."""
    key = json.dumps(_look_free(g), sort_keys=True, default=list)
    levels = int(min(max(g.subdivisions, 0), MOST_SUBDIVISIONS))
    f = _cached(key, levels, True)
    if f.open_at(x):
        f = _cached(key, levels, False)
    p = sheet = _beneath(f, g, x, f.points(x), over) if over else f.points(x)
    if g.solidify and g.solid_offset:  # the sheet drawn moves across itself, and what is sewn on goes with it
        half = np.full(len(g.panels), 0.5 * g.solid_thickness) if g.solid_thickness else half_thickness(g)
        p = p + vertex_normals(p, f.mesh.triangles) * (float(g.solid_offset) * half[np.asarray(f.mesh.vertex_panel)])[:, None]
    thread, metal = [], []
    tr = _trims(key, levels, f.weld.max() + 1 < len(f.weld) or not len(f.pairs))
    if tr is not None:
        if g.solidify and g.solid_thickness:
            tr = replace(tr, thickness=g.solid_thickness)
        if g.render_stitches:
            by: dict = {}
            for c, r in zip(tr.curves(p), tr.runs, strict=True):
                by.setdefault(tuple(r.style.color), []).append((c, r.style.diameter))
            for loose, fr in zip(tr.loose(p), tr.frays, strict=True):
                by.setdefault(tuple(fr.style.color), []).extend((c, fr.style.diameter) for c in loose)
            thread = [(*threads(cs), rgb) for rgb, cs in by.items()]
        metal = [(v, t, fp.style.color, fp.style.metal) for (v, t), fp in zip(tr.meshes(p), tr.fasteners, strict=True)]
    up, sewn, extra = _tailored(g, f.mesh, p, key, levels)
    thread += sewn
    if up is not None and over:
        up = _pressed(g, sheet, up, over)
    if any(sheet_of(q.material).lock for q in g.panels):  # linked rings: the sheet that carried them isn't drawn
        none = np.zeros((0, 3), np.int64)
        return Drawn(p, none, np.zeros(0, np.int64), f.mesh.rest, thread, metal, extra, _rings(g, x, key))
    if not g.solidify:
        return Drawn(p, f.mesh.triangles, f.mesh.tri_panel, f.mesh.rest, thread, metal, extra)
    return Drawn(*solid(g, f.mesh, sheet, up), thread, metal, extra)


@lru_cache(maxsize=16)
def _places(key: str, panel: int, inner: float, wire: float):
    mesh = _cached(key, 0, True).mesh
    tris = np.asarray(mesh.triangles)[np.asarray(mesh.tri_panel) == panel]
    return tris, mail.places(mesh.rest, tris, inner, wire)


def _rings(g, x: np.ndarray, key: str) -> list:
    """Every ring of a mail garment on this frame. They ride the cloth's own points: subdividing slides the finer ones about in
    the sheet a little, which no fabric shows but rings do."""
    f = _cached(key, 0, True)
    mesh, p = f.mesh, f.points(x)
    size = g.rings or {}
    inner, wire = float(size.get("inner", mail.INNER)), float(size.get("wire", mail.WIRE))
    one = mail.ring(inner, wire)
    n = vertex_normals(p, mesh.triangles)
    out = []
    for i, q in enumerate(g.panels):
        tris, pl = _places(key, i, inner, wire)
        if len(pl.tri):
            out.append((f"{q.name}.rings", *one, q.material, mail.rings(pl, p, tris, mesh.rest, n, inner, wire)))
    return out


@lru_cache(maxsize=8)
def _quilting(key: str, levels: int, spacing: float):
    from ..scene.scene import garment_from_dict

    g = garment_from_dict(json.loads(key))
    mesh = _cached(key, levels, True).mesh  # the same points either way: only the joining differs
    plain = {i for i, p in enumerate(g.panels) if p.name.startswith(("collar", "pocket", "neckband", "cuff"))}
    return trimmings.puff(mesh, spacing, plain), trimmings.quilt_threads(mesh, spacing, plain)


def _tailored(g, mesh, p: np.ndarray, key: str, levels: int) -> tuple[np.ndarray | None, list, list]:
    """Quilting, bound edges and zippers on this frame: how far the outer face puffs up, threads, and meshes."""
    zips = [c for c in g.closures if c["kind"] == "zipper"]
    if not (g.quilt or g.bindings or zips):
        return None, [], []
    n = vertex_normals(p, mesh.triangles)
    half = np.full(len(g.panels), 0.5 * g.solid_thickness) if g.solid_thickness else half_thickness(g)
    if not g.solidify:
        half = np.zeros(len(g.panels))
    index = {q.name: i for i, q in enumerate(g.panels)}
    up, thread, extra = None, [], []
    if g.quilt:
        up, (ids, w) = _quilting(key, levels, float(g.quilt["spacing"]))
        if g.render_stitches and len(ids):
            lift = half[np.asarray(mesh.vertex_panel)[ids[:, 0, 0]]] + 0.3 * trimmings.THREAD
            ends = np.einsum("sek,sekd->sed", w, p[ids]) + np.einsum("sek,sekd->sed", w, n[ids]) * lift[:, None, None]
            thread.append((*threads([(e, trimmings.THREAD) for e in ends], 4), tuple(g.quilt.get("color", (0.55, 0.50, 0.40)))))
    for k, b in enumerate(g.bindings):
        i = index.get(b["panel"])
        if i is not None:
            v, t = trimmings.binding(mesh, p, n, i, int(b["edge"]), float(b["width"]), half[i])
            extra.append((f"binding{k + 1}", v, t, b["material"]))
    for c in zips:
        a, b = (index[c["a"]], int(c["a_edge"])), (index[c["b"]], int(c["b_edge"]))
        extra.append((f"{c['name']}_zipper", *trimmings.zipper(mesh, p, n, a, b, half[a[0]]), c.get("material", "brass")))
    return up, thread, extra


def solid(g, mesh, p: np.ndarray, puff: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sh = hero_shell(g, mesh, p, hem_segments=4 if g.solid_rim else 1, thickness=g.solid_thickness or None, offset=g.solid_offset, puff=puff)
    tris, panel = np.asarray(sh.triangles, np.int64), sh.panel
    if not g.solid_rim:
        keep = sh.side != 0
        tris, panel = tris[keep], panel[keep]
    rim = np.unique(boundary_edges(mesh.triangles).ravel())  # as hero_shell lays its points: both faces, then a ring at each edge point
    ring = (len(sh.points) - 2 * len(p)) // max(len(rim), 1)
    return sh.points, tris, panel, np.concatenate([mesh.rest, mesh.rest, np.repeat(mesh.rest[rim], ring, axis=0)])


def slab(p: np.ndarray, tris: np.ndarray, thickness: float) -> tuple[np.ndarray, np.ndarray]:
    """A strip of cloth or leather with its thickness: both faces and the cut edges between them."""
    p, tris = np.asarray(p, float), np.asarray(tris, np.int64)
    n = vertex_normals(p, tris) * 0.5 * thickness
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    key = np.sort(e, axis=1)
    _, back, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    a, b = e[count[back.ravel()] == 1].T
    m = len(p)
    # the walls have points of their own, so the edge stays crisp
    walls = np.concatenate([(p + n)[a], (p + n)[b], (p - n)[a], (p - n)[b]])
    i, k = np.arange(len(a)) + 2 * m, len(a)
    side = np.concatenate([np.stack([i, i + 2 * k, i + 3 * k], 1), np.stack([i, i + 3 * k, i + k], 1)])
    return np.concatenate([p + n, p - n, walls]), np.concatenate([tris, tris[:, ::-1] + m, side])


def threads(curves, sides: int = THREAD_SIDES) -> tuple[np.ndarray, np.ndarray]:
    """Round tubes along ``curves`` [(points (n, 3), diameter)], as one mesh."""
    pts, tris, base = [], [], 0
    th = 2.0 * np.pi * np.arange(sides) / sides
    for c, d in curves:
        c = np.asarray(c, float)
        if len(c) < 2:
            continue
        step = np.linalg.norm(np.diff(c, axis=0), axis=1)
        c = c[np.concatenate([[True], step > 1e-7])]
        if len(c) < 2:
            continue
        t = np.gradient(c, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
        ref = np.eye(3)[np.argmin(np.abs(t), axis=1)]
        u = np.cross(t, ref)
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
        for i in range(1, len(u)):  # carried along the thread, so the tube does not twist
            v = u[i - 1] - t[i] * float(u[i - 1] @ t[i])
            ln = np.linalg.norm(v)
            if ln > 1e-6:
                u[i] = v / ln
        w = np.cross(t, u)
        ring = c[:, None] + 0.5 * d * (np.cos(th)[None, :, None] * u[:, None] + np.sin(th)[None, :, None] * w[:, None])
        n = len(c)
        pts += [ring.reshape(-1, 3), c[[0, -1]]]
        i = np.arange(n - 1)[:, None] * sides + base
        a, b = np.arange(sides)[None], (np.arange(sides)[None] + 1) % sides
        q = np.stack([np.stack([i + a, i + b, i + sides + b], -1), np.stack([i + a, i + sides + b, i + sides + a], -1)])
        tris.append(q.reshape(-1, 3))
        k = np.arange(sides)
        last = base + (n - 1) * sides
        end = base + n * sides
        tris.append(np.column_stack([np.full(sides, end), base + (k + 1) % sides, base + k]))
        tris.append(np.column_stack([np.full(sides, end + 1), last + k, last + (k + 1) % sides]))
        base = end + 2
    if not pts:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    return np.concatenate(pts), np.concatenate(tris)
