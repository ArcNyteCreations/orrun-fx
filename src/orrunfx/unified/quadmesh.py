# SPDX-License-Identifier: GPL-3.0-or-later
"""F6: clean quad meshes from fields (docs/FIELD_MODELING.md "F6 Clean topology").

The input is a brick store (``bricks.BrickStore``, U1) and, when there is one, the field model it was made from.
The store's level-0 dual contouring mesh (``views.quads``, U2) is the dense surface: its vertices sit on the
stored sharp-edge planes, so creases run along chains of its edges. From it:

1. **Creases and corners.** Dense edges whose two faces meet at more than ``crease_angle`` are creases; a
   vertex where other than two crease edges meet is a corner. With a field model, edges between faces made by
   different ``shape`` nodes are boundaries too (kept as loops but not sharpened).
2. **Hierarchy.** The dense vertices are clustered into levels (a voxel grid per level, split into connected
   pieces so a cluster never spans a crease or two sides of a thin wall). The finest solve level has about four
   vertices per output edge; coarser levels halve it until a few hundred vertices remain.
3. **Cross field.** One direction per vertex up to quarter turns (4-RoSy), smoothed coarse to fine with
   Gauss-Seidel sweeps over graph colours. It starts on the principal curvature directions (from the field's
   second derivatives where a model is given, from the dense normals otherwise) and is pinned to the crease
   tangent on crease vertices.
4. **Position field.** One lattice point per vertex (4-PoSy, spacing = the target edge), smoothed the same way;
   on creases the lattice line runs through the crease, on corners the lattice point is the corner.
5. **Extraction.** Neighbouring vertices whose lattice points coincide merge into one output vertex; those one
   lattice step apart become an output edge. Faces are the cycles of that graph, walked in the order the cross
   field gives around each vertex. Odd faces next to each other are merged and split into quads, doublets
   removed.
6. **Fit.** Vertices are relaxed in the tangent plane for even quads and projected back onto the exact surface
   (Newton steps on the model or the store); crease vertices slide along the crease, corners stay put.
7. **UVs.** Seams on creases and shape boundaries, charts split until each one unwraps flat within the stretch
   limit (least-squares conformal start, as-rigid-as-possible refine), then packed.

The algorithm follows the published field-aligned approach of Instant Meshes (Jakob et al. 2015, BSD-3) and
QuadriFlow (Huang et al. 2018, MIT) in outline; the code is our own. ``quality`` measures a result against the
F6 gate and ``python -m orrunfx.unified.quadmesh`` runs the gate set.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core import native
from . import bricks as B
from . import views as VW

CREASE_ANGLE = 35.0  # degrees between the faces of a dense edge that make it a crease
_ROT4 = 4


# -- small vector helpers -------------------------------------------------------------------------------------------
def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30)


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("...i,...i->...", a, b)


def _tangent(v: np.ndarray, n: np.ndarray) -> np.ndarray:
    return v - n * _dot(v, n)[..., None]


def _any_perp(n: np.ndarray) -> np.ndarray:
    a = np.where((np.abs(n[:, 0]) < 0.9)[:, None], [1.0, 0, 0], [0, 1.0, 0])
    return _unit(np.cross(n, a))


def _bincount3(idx: np.ndarray, w: np.ndarray, n: int) -> np.ndarray:
    return np.stack([np.bincount(idx, w[:, k], n) for k in range(w.shape[1])], 1)


# -- the dense surface ---------------------------------------------------------------------------------------------
@dataclass
class Dense:
    """The store's level-0 dual contouring mesh with its creases."""

    V: np.ndarray  # (n, 3)
    N: np.ndarray  # (n, 3) unit
    Q: np.ndarray  # (f, 4)
    E: np.ndarray  # (e, 2) undirected edges, i < j
    crease: np.ndarray  # (e,) bool: a crease edge
    boundary: np.ndarray  # (e,) bool: a shape boundary (not a crease)
    corner: np.ndarray  # (n,) bool
    on_crease: np.ndarray  # (n,) bool: a vertex on a crease (corners included)
    T: np.ndarray  # (n, 3) unit crease tangent (0 off creases)
    area: np.ndarray  # (n,) area per vertex
    shape: np.ndarray | None = None  # (n,) int shape id from the model
    cell: float = 1.0


def _one_corner_each(V: np.ndarray, ce: np.ndarray, corner: np.ndarray, T: np.ndarray, reach: float):
    """Cells next to a corner can carry three planes too, so a corner can come out as a small cluster of corner
    vertices. Keep one per cluster (within ``reach``): the one with the most crease edges, then the one farthest
    out from the cluster's middle (the real corner is its tip); the rest become crease vertices along their
    crease edges."""
    ci = np.nonzero(corner)[0]
    if len(ci) < 2:
        return corner, T
    from scipy.spatial import KDTree

    pairs = KDTree(V[ci]).query_pairs(reach, output_type="ndarray")
    if not len(pairs):
        return corner, T
    lab = _components(len(ci), pairs)
    deg = np.bincount(ce.ravel(), minlength=len(V))[ci]
    keep = np.zeros(len(ci), bool)
    for c in np.unique(lab):
        m = np.nonzero(lab == c)[0]
        if len(m) == 1:
            keep[m] = True
            continue
        mid = V[ci[m]].mean(0)
        score = deg[m] * 1e6 + np.linalg.norm(V[ci[m]] - mid, axis=1)
        keep[m[np.argmax(score)]] = True
    drop = ci[~keep]
    corner = corner.copy()
    corner[drop] = False
    T = T.copy()
    d = _unit(V[ce[:, 1]] - V[ce[:, 0]])
    for v in drop:  # direction along its crease edges (signs lined up with the first)
        m = (ce[:, 0] == v) | (ce[:, 1] == v)
        if m.any():
            dd = d[m] * np.where(ce[m, 0] == v, 1.0, -1.0)[:, None]
            dd *= np.sign(dd @ dd[0] + 1e-30)[:, None]
            T[v] = _unit(dd.sum(0))
    return corner, T


def _edges_of(Q: np.ndarray):
    """Undirected edges of quads (i < j), each quad side's edge index, and per edge its (up to) two faces."""
    side = np.stack([Q, np.roll(Q, -1, 1)], -1).reshape(-1, 2)
    lo, hi = side.min(1), side.max(1)
    key = lo * (int(Q.max()) + 1) + hi
    uk, inv = np.unique(key, return_inverse=True)
    n1 = int(Q.max()) + 1
    E = np.stack([uk // n1, uk % n1], 1)
    face = np.repeat(np.arange(len(Q)), 4)
    order = np.argsort(inv, kind="stable")
    first = np.full(len(uk), -1, np.int64)
    second = np.full(len(uk), -1, np.int64)
    inv_s, face_s = inv[order], face[order]
    start = np.r_[0, np.nonzero(np.diff(inv_s))[0] + 1]
    first[inv_s[start]] = face_s[start]
    nxt = start + 1
    ok = nxt < len(inv_s)
    ok[ok] &= inv_s[nxt[ok]] == inv_s[start[ok]]
    second[inv_s[start[ok]]] = face_s[nxt[ok]]
    return E, inv.reshape(-1, 4), first, second


def _dc_mesh(store: B.BrickStore):
    """Level 0's dual contouring mesh (as ``views.quads``) and each vertex's global cell."""
    st = VW._resolved(store)
    surf, es = VW.surface(st, 0, _edges=True)
    ck = np.concatenate([e[0] for e in es]) if es else np.zeros((0, 4), np.int64)
    vi = np.minimum(np.searchsorted(surf.key, ck), max(len(surf.key) - 1, 0))
    ok = (surf.key[vi] == ck).all(1) if len(surf.key) else np.zeros(len(ck), bool)
    k = surf.key
    m = (1 << VW.KEY_BITS) - 1
    gc = np.stack([k & m, (k >> VW.KEY_BITS) & m, (k >> (2 * VW.KEY_BITS)) & m], 1) - 1
    return st, surf.P.astype(np.float64), _unit(surf.N.astype(np.float64)), vi[ok].astype(np.int64), gc


def _planes(st: B.BrickStore, gc: np.ndarray):
    """The stored sharp-edge planes of each vertex's cell whose crease runs through it: count (0 where none, or
    in a face cell beside a crease, whose record only sharpens the read), normals (m, 3, 3)."""
    L = st.levels[0]
    cnt = np.zeros(len(gc), np.int64)
    nrm = np.zeros((len(gc), B.EDGE_PLANES, 3))
    if not len(L.edge_cell):
        return cnt, nrm
    bi = L.find(gc >> 3)
    loc = gc & 7
    cid = bi * 512 + loc[:, 2] * 64 + loc[:, 1] * 8 + loc[:, 0]
    ec = np.asarray(L.edge_cell).astype(np.int64)
    j = np.minimum(np.searchsorted(ec, cid), len(ec) - 1)
    hit = (bi >= 0) & (ec[j] == cid)
    hit[hit] = B.crease_through(np.asarray(L.edge_planes)[j[hit]], B.CREASE_SLACK)  # not a face cell beside one
    pl = np.asarray(L.edge_planes)[j[hit]]
    cnt[hit] = pl[:, 0] & 3
    for k in range(B.EDGE_PLANES):
        nrm[hit, k] = B.oct_decode(pl[:, 1 + 3 * k : 3 + 3 * k])
    return cnt, nrm


def dense(store: B.BrickStore, model=None, crease_angle: float = CREASE_ANGLE, shapes: bool = True) -> Dense:
    """The dense surface of ``store`` (level 0). Creases come from the store's sharp-edge planes (an edge cell
    with two planes meeting at more than ``crease_angle`` is a crease, three planes a corner, the crease runs
    along both planes); a store without them (a mesh import) falls back to the faces' dihedral angles."""
    st, V, N, Q, gc = _dc_mesh(store)
    if not len(Q):
        raise ValueError("the store holds no surface")
    used = np.unique(Q)
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    V, N, Q, gc = V[used], N[used], remap[Q], gc[used]
    n = len(V)
    E, _, f0, f1 = _edges_of(Q)
    cos_c = np.cos(np.radians(crease_angle))
    cnt, pn = _planes(st, gc)
    # dihedral creases: the faces either side of an edge (all a mesh import has; grid-aligned creases have no
    # stored planes either, since the corners already hold them exactly)
    fn = _unit(np.cross(V[Q[:, 2]] - V[Q[:, 0]], V[Q[:, 3]] - V[Q[:, 1]]))
    both = (f0 >= 0) & (f1 >= 0)
    cosd = np.ones(len(E))
    cosd[both] = _dot(fn[f0[both]], fn[f1[both]])
    dih = (cosd < cos_c) | ~both
    on_crease = np.zeros(n, bool)
    corner = np.zeros(n, bool)
    T = np.zeros((n, 3))
    du = _unit(V[E[:, 1]] - V[E[:, 0]])
    r = np.arange(n)
    if (cnt > 0).any():
        c01 = _dot(pn[:, 0], pn[:, 1])
        c02, c12 = _dot(pn[:, 0], pn[:, 2]), _dot(pn[:, 1], pn[:, 2])
        on_crease = (cnt >= 2) & (c01 < cos_c)
        det = np.abs(_dot(pn[:, 0], np.cross(pn[:, 1], pn[:, 2])))
        # a corner needs three planes that really point three ways (a third plane in the span of the other two
        # is a poor fit along an edge, not a corner)
        corner = (cnt == 3) & on_crease & (c02 < cos_c) & (c12 < cos_c) & (det > 0.3)
        on_crease |= (cnt == 3) & ((c02 < cos_c) | (c12 < cos_c))
        pairs = np.stack([c01, np.where(cnt == 3, c02, 2), np.where(cnt == 3, c12, 2)], 1)
        w = np.argmin(pairs, 1)  # the crease runs along the two planes that differ most
        T = _unit(np.cross(pn[r, np.choose(w, [0, 0, 1])], pn[r, np.choose(w, [1, 2, 2])]))
        T *= (on_crease & ~corner)[:, None]
    planed = on_crease.copy()  # planes that make no crease (or a poor fit) defer to the dihedral test
    along = lambda a: corner[a] | (np.abs(_dot(du, T[a])) > 0.7)  # noqa: E731
    a0, a1 = E[:, 0], E[:, 1]
    crease = on_crease[a0] & on_crease[a1] & along(a0) & along(a1) & ~(corner[a0] & corner[a1])
    # dihedral creases between cells without planes, and from such a cell onto a planed crease along it
    crease |= dih & ~planed[a0] & ~planed[a1]
    crease |= dih & (~planed[a0] & on_crease[a1] & along(a1) | ~planed[a1] & on_crease[a0] & along(a0))
    free = ~planed
    deg = np.bincount(E[crease].ravel(), minlength=n)
    dv = free & (deg > 0)
    on_crease |= dv
    corner |= dv & (deg != 2)
    ce = E[crease]
    d = _unit(V[ce[:, 1]] - V[ce[:, 0]])
    ref = T.copy()
    for a in (1, 0):
        m = dv[ce[:, a]]
        ref[ce[m, a][::-1]] = d[m][::-1]
    ref[~dv] = T[~dv]
    acc = np.zeros((n, 3))
    for a in (0, 1):
        sg = np.sign(_dot(d, ref[ce[:, a]]))
        sg[sg == 0] = 1
        acc += _bincount3(ce[:, a], d * sg[:, None], n)
    T = np.where(dv[:, None], _unit(acc), T) * (on_crease & ~corner)[:, None]
    corner, T = _one_corner_each(V, ce, corner, T, 2.5 * float(st.cell))
    shape = None
    boundary = np.zeros(len(E), bool)
    if model is not None and shapes and hasattr(model, "evaluate"):
        _, sid = model.evaluate(V)
        shape = np.asarray(sid, np.int64).reshape(-1)
        boundary = (shape[E[:, 0]] != shape[E[:, 1]]) & ~crease
    fa = 0.5 * np.linalg.norm(np.cross(V[Q[:, 2]] - V[Q[:, 0]], V[Q[:, 3]] - V[Q[:, 1]]), axis=1)
    area = np.bincount(Q.ravel(), np.repeat(fa / 4, 4), n)
    return Dense(V, N, Q, E, crease, boundary, corner, on_crease, T, area, shape, float(st.cell))


# -- hierarchy -----------------------------------------------------------------------------------------------------
@dataclass
class Level:
    V: np.ndarray  # (n, 3) mean position
    N: np.ndarray  # (n, 3) unit normal
    area: np.ndarray  # (n,)
    E: np.ndarray  # (e, 2) i < j
    w: np.ndarray  # (e,) edge weights
    crease: np.ndarray  # (n,) bool
    corner: np.ndarray  # (n,) bool
    T: np.ndarray  # (n, 3) crease tangent
    members: np.ndarray  # (n_dense,) cluster of every dense vertex
    spacing: float
    Kdir: np.ndarray | None = None  # (n, 3) principal direction (curvature) or None
    Kw: np.ndarray | None = None  # (n,) its confidence


def _components(n: int, E: np.ndarray) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if not len(E):
        return np.arange(n)
    g = coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n))
    return connected_components(g, directed=False)[1]


def _cluster(d: Dense, h: float, keep_corners: bool) -> np.ndarray:
    """Cluster id of every dense vertex for a grid of size ``h``: same voxel, same kind (crease or face) and
    connected inside the voxel through edges of that kind with similar normals."""
    vox = np.floor((d.V - d.V.min(0)) / h).astype(np.int64)
    vk = (vox[:, 0] * 1_000_003 + vox[:, 1]) * 1_000_003 + vox[:, 2]
    i, j = d.E[:, 0], d.E[:, 1]
    kind_i, kind_j = d.on_crease[i], d.on_crease[j]
    same = (vk[i] == vk[j]) & (kind_i == kind_j)
    same &= np.where(kind_i, d.crease, _dot(d.N[i], d.N[j]) > 0.6)
    if keep_corners:
        same &= ~d.corner[i] & ~d.corner[j]
    return _components(len(d.V), d.E[same])


def _level(d: Dense, lab: np.ndarray, spacing: float) -> Level:
    _, lab = np.unique(lab, return_inverse=True)
    n = int(np.max(lab)) + 1
    a = d.area + 1e-30
    cnt_a = np.bincount(lab, a, n)
    V = _bincount3(lab, d.V * a[:, None], n) / cnt_a[:, None]
    N = _unit(_bincount3(lab, d.N * a[:, None], n))
    crease = np.bincount(lab, d.on_crease, n) > 0
    corner = np.bincount(lab, d.corner, n) > 0
    # a crease cluster's position is its crease vertices' mean (on the crease line)
    cw = d.on_crease * a
    cs = np.bincount(lab, cw, n)
    Vc = _bincount3(lab, d.V * cw[:, None], n) / np.maximum(cs, 1e-30)[:, None]
    V = np.where(crease[:, None], Vc, V)
    kw = d.corner.astype(np.float64)
    ks = np.bincount(lab, kw, n)
    Vk = _bincount3(lab, d.V * kw[:, None], n) / np.maximum(ks, 1e-30)[:, None]
    V = np.where(corner[:, None], Vk, V)
    # crease tangent: sign-aligned mean
    T = np.zeros((n, 3))
    ref = np.zeros((n, 3))
    ci = np.nonzero(d.on_crease & ~d.corner)[0]
    ref[lab[ci[::-1]]] = d.T[ci[::-1]]
    s = np.sign(_dot(d.T[ci], ref[lab[ci]]))
    s[s == 0] = 1
    T = _unit(_bincount3(lab[ci], d.T[ci] * (s * a[ci])[:, None], n)) if len(ci) else T
    T = _tangent(T, N)
    T = _unit(T) * (crease & ~corner)[:, None]
    e = lab[d.E]
    e = e[e[:, 0] != e[:, 1]]
    e = np.sort(e, 1)
    key = e[:, 0] * n + e[:, 1]
    uk, c = np.unique(key, return_counts=True)
    E = np.stack([uk // n, uk % n], 1)
    return Level(V, N, cnt_a, E, c.astype(np.float64), crease, corner, T, lab, spacing)


def hierarchy(d: Dense, edge: float, per_edge: float = 4.0, min_vertices: int = 200) -> list[Level]:
    """Levels from fine (spacing ``edge / per_edge``) to coarse."""
    h = max(edge / per_edge, d.cell)
    levels = []
    while True:
        lv = _level(d, _cluster(d, h, keep_corners=not levels), h)
        levels.append(lv)
        if len(lv.V) <= min_vertices or len(levels) > 14:
            break
        if len(levels) > 1 and len(lv.V) > 0.85 * len(levels[-2].V):  # clusters stopped merging
            levels.pop()
            break
        h *= 2
    return levels


# -- graph colouring (Gauss-Seidel sweeps run one colour at a time) -------------------------------------------------
def _colours(n: int, E: np.ndarray, seed: int = 0) -> list[np.ndarray]:
    """Independent sets covering all vertices (Jones-Plassmann with random priorities)."""
    rng = np.random.default_rng(seed)
    pri = rng.random(n)
    left = np.ones(n, bool)
    out = []
    i, j = np.concatenate([E[:, 0], E[:, 1]]), np.concatenate([E[:, 1], E[:, 0]])
    while left.any():
        act = left[i] & left[j]
        beat = np.zeros(n, bool)
        beat[i[act & (pri[j] > pri[i])]] = True
        pick = left & ~beat
        out.append(np.nonzero(pick)[0])
        left &= ~pick
    return out


class _Graph:
    """Directed adjacency sorted by source, with each colour's slice of it."""

    def __init__(self, lv: Level, seed: int = 0):
        n = len(lv.V)
        src = np.concatenate([lv.E[:, 0], lv.E[:, 1]])
        dst = np.concatenate([lv.E[:, 1], lv.E[:, 0]])
        w = np.concatenate([lv.w, lv.w])
        self.n = n
        self.sets = []
        for c in _colours(n, lv.E, seed):
            mask = np.zeros(n, bool)
            mask[c] = True
            sel = mask[src]
            self.sets.append((c, src[sel], dst[sel], w[sel]))


# -- orientation field (4-RoSy) -------------------------------------------------------------------------------------
def _orient_compat(q0, n0, q1, n1):
    """Neighbour direction q1 turned by the quarter turn (and sign) that best matches q0, expressed in q0's own
    representative (so averaging works)."""
    t1 = np.cross(n1, q1)
    d0, d1 = _dot(q0, q1), _dot(q0, t1)
    use_t = np.abs(d1) > np.abs(d0)
    b = np.where(use_t[:, None], t1, q1)
    s = np.sign(np.where(use_t, d1, d0))
    s[s == 0] = 1
    return b * s[:, None]


def _orient_sweep(lv: Level, g: _Graph, Q: np.ndarray) -> None:
    for c, src, dst, w in g.sets:
        sug = _orient_compat(Q[src], lv.N[src], Q[dst], lv.N[dst]) * w[:, None]
        acc = _bincount3(src, sug, g.n)[c]
        q = _unit(_tangent(acc, lv.N[c]))
        bad = np.linalg.norm(acc, axis=1) < 1e-20
        q[bad] = Q[c][bad]
        Q[c] = q
        _pin_orient(lv, Q, c)


def _pin_orient(lv: Level, Q: np.ndarray, idx: np.ndarray | None = None) -> None:
    sel = (lv.crease & ~lv.corner) if idx is None else None
    if idx is None:
        idx = np.flatnonzero(sel)
    else:
        idx = idx[lv.crease[idx] & ~lv.corner[idx]]
    if len(idx):
        Q[idx] = _unit(_tangent(lv.T[idx], lv.N[idx]))


# -- position field (4-PoSy) ----------------------------------------------------------------------------------------
def _middle(p0, n0, p1, n1):
    """A point between p0 and p1 that lies near both tangent planes (Instant Meshes' construction)."""
    n0p0, n0p1 = _dot(n0, p0), _dot(n0, p1)
    n1p1, n1p0 = _dot(n1, p1), _dot(n1, p0)
    n0n1 = _dot(n0, n1)
    den = 1.0 / (1.0 - n0n1 * n0n1 + 1e-4)
    l0 = 2 * (n0p1 - n0p0 - n0n1 * (n1p0 - n1p1)) * den
    l1 = 2 * (n1p0 - n1p1 - n0n1 * (n0p1 - n0p0)) * den
    return 0.5 * (p0 + p1) - 0.25 * (n0 * l0[:, None] + n1 * l1[:, None])


def _pos_compat(v0, n0, q0, o0, v1, n1, q1, o1, s0, s1):
    """A pair of lattice points of the two vertices that (nearly) coincide near their middle: the second
    lattice's point nearest the middle, and the first lattice's point nearest that. Returns (point on lattice
    0, point on lattice 1, integer index of the first relative to o0, of the second relative to o1 in q0's
    frame, their distance)."""
    q1 = _orient_compat(q0, n0, q1, n1)
    t0, t1 = np.cross(n0, q0), np.cross(n1, q1)
    mid = _middle(v0, n0, v1, n1)
    b1 = _round4(o1, q1, t1, mid, s1)
    b0 = _round4(o0, q0, t0, b1, s0)
    i0 = np.round(np.stack([_dot(b0 - o0, q0), _dot(b0 - o0, t0)], 1) / s0[:, None])
    i1 = np.round(np.stack([_dot(b1 - o1, q1), _dot(b1 - o1, t1)], 1) / s1[:, None])
    return b0, b1, i0, i1, np.linalg.norm(b0 - b1, axis=1)


def _round4(o, q, t, p, s):
    return o + q * (np.round(_dot(q, p - o) / s) * s)[:, None] + t * (np.round(_dot(t, p - o) / s) * s)[:, None]


def _pos_sweep(lv: Level, g: _Graph, Q: np.ndarray, O: np.ndarray, S: np.ndarray) -> None:
    for c, src, dst, w in g.sets:
        b0, b1, _, _, _ = _pos_compat(
            lv.V[src], lv.N[src], Q[src], O[src], lv.V[dst], lv.N[dst], Q[dst], O[dst], S[src], S[dst]
        )
        sug = (b1 - (b0 - O[src])) * w[:, None]
        tot = np.bincount(src, w, g.n)[c]
        o = _bincount3(src, sug, g.n)[c] / np.maximum(tot, 1e-30)[:, None]
        v, n, q = lv.V[c], lv.N[c], Q[c]
        o = o - n * _dot(n, o - v)[:, None]
        o = np.where((tot > 0)[:, None], o, O[c])
        O[c] = _round4(o, q, np.cross(n, q), v, S[c])
        _pin_pos(lv, Q, O, c, S)


def _pos_sweeps(lv: Level, g: _Graph, Q: np.ndarray, O: np.ndarray, S: np.ndarray, iters: int,
                use_native: bool | None = None) -> None:
    """``iters`` position sweeps over ``O``, in place."""
    if not native.wants("quad_positions", use_native):
        for _ in range(iters):
            _pos_sweep(lv, g, Q, O, S)
        return
    # neighbours by vertex, each vertex's in the order the sweep adds them
    src = np.concatenate([lv.E[:, 0], lv.E[:, 1]])
    by = np.argsort(src, kind="stable")
    kind = np.where(lv.corner, 2, lv.crease).astype(np.uint8)
    sets = [c for c, *_ in g.sets]
    out = np.ascontiguousarray(O, np.float64)
    core = native._core
    assert core is not None
    core.quad_positions(
        *(np.ascontiguousarray(a, np.float64) for a in (lv.V, lv.N, Q)), out, np.ascontiguousarray(S, np.float64), kind,
        np.concatenate([[0], np.cumsum(np.bincount(src, minlength=g.n))]).astype(np.int64),
        np.concatenate([lv.E[:, 1], lv.E[:, 0]])[by].astype(np.int64), np.concatenate([lv.w, lv.w])[by],
        np.concatenate(sets).astype(np.int64), np.cumsum([0, *map(len, sets)]).astype(np.int64), int(iters))
    if out is not O:
        O[:] = out


def _pin_pos(lv: Level, Q, O, idx, S):
    cr = idx[lv.crease[idx] & ~lv.corner[idx]]
    if len(cr):
        v, q, s = lv.V[cr], Q[cr], S[cr]
        o = v + q * _dot(q, O[cr] - v)[:, None]  # the lattice line through the crease, phase kept
        O[cr] = o + q * (np.round(_dot(q, v - o) / s) * s)[:, None]
    k = idx[lv.corner[idx]]
    O[k] = lv.V[k]


# -- curvature directions -------------------------------------------------------------------------------------------
def _curvature(lv: Level, model=None, h: float | None = None) -> None:
    """Principal direction of largest |curvature| per vertex and a confidence (anisotropy). From the model's
    Hessian when a model is given (central differences of its gradient), else from neighbour normals."""
    n = len(lv.V)
    if model is not None and hasattr(model, "gradient"):
        h = h or 0.25 * lv.spacing
        P = _project(model, lv.V, 2)
        H = np.zeros((n, 3, 3))
        for a in range(3):
            e = np.zeros(3)
            e[a] = h
            H[:, :, a] = (np.asarray(model.gradient(P + e)) - np.asarray(model.gradient(P - e))) / (2 * h)
        H = 0.5 * (H + H.transpose(0, 2, 1))
    else:
        # fit dN = S dP over the neighbours, in 3D (least squares)
        i, j = np.concatenate([lv.E[:, 0], lv.E[:, 1]]), np.concatenate([lv.E[:, 1], lv.E[:, 0]])
        dP, dN = lv.V[j] - lv.V[i], lv.N[j] - lv.N[i]
        A = np.zeros((n, 3, 3))
        Bm = np.zeros((n, 3, 3))
        np.add.at(A, i, dP[:, :, None] * dP[:, None, :])
        np.add.at(Bm, i, dP[:, :, None] * dN[:, None, :])
        A += np.eye(3)[None] * (1e-6 * lv.spacing**2)
        H = np.linalg.solve(A, Bm)
        H = 0.5 * (H + H.transpose(0, 2, 1))
    Nn = lv.N
    Pm = np.eye(3)[None] - Nn[:, :, None] * Nn[:, None, :]
    S = Pm @ H @ Pm
    w, U = np.linalg.eigh(S)
    # the two tangent eigenvalues: drop the one whose vector is closest to the normal
    nd = np.abs(np.einsum("nij,ni->nj", U, Nn))
    order = np.argsort(nd, 1)[:, :2]
    r = np.arange(n)
    k1, k2 = w[r, order[:, 0]], w[r, order[:, 1]]
    u1, u2 = U[r, :, order[:, 0]], U[r, :, order[:, 1]]
    big = np.abs(k1) >= np.abs(k2)
    lv.Kdir = _unit(_tangent(np.where(big[:, None], u1, u2), Nn))
    kmax = np.maximum(np.abs(k1), np.abs(k2))
    lv.Kw = np.clip(np.abs(np.abs(k1) - np.abs(k2)) / np.maximum(kmax, 1e-12), 0, 1) * (kmax * lv.spacing > 0.02)
    lv.Kw[lv.crease] = 0


# -- the smoothest cross field (one sparse solve: no local minima) --------------------------------------------------
def _frames(N: np.ndarray):
    e1 = _any_perp(N)
    return e1, np.cross(N, e1)


def _transport(a: np.ndarray, n_from: np.ndarray, n_to: np.ndarray) -> np.ndarray:
    """Vectors ``a`` turned by the smallest rotation taking ``n_from`` onto ``n_to``."""
    ax = np.cross(n_from, n_to)
    c = _dot(n_from, n_to)
    k = 1.0 / np.maximum(1.0 + c, 1e-9)
    # Rodrigues for unit vectors: R a = a c + (ax x a) + ax (ax . a) / (1 + c)
    return a * c[:, None] + np.cross(ax, a) + ax * (_dot(ax, a) * k)[:, None]


def orient_global(lv: Level, curv: float = 0.1) -> np.ndarray:
    """The smoothest 4-direction field (as complex u = exp(4i theta) per vertex in a local frame, a sparse
    Hermitian solve), pinned to the crease tangents and pulled towards the principal curvature directions where
    the surface is clearly curved one way. Returns unit directions (n, 3)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    n = len(lv.V)
    e1, e2 = _frames(lv.N)
    i, j = lv.E[:, 0], lv.E[:, 1]
    r = _transport(e1[j], lv.N[j], lv.N[i])
    rho = np.arctan2(_dot(r, e2[i]), _dot(r, e1[i]))  # j's frame angle seen in i's frame
    c = np.exp(4j * rho)
    w = lv.w
    rows = np.concatenate([i, j, i, j])
    cols = np.concatenate([i, j, j, i])
    vals = np.concatenate([w, w, -w * c, -w * np.conj(c)]).astype(np.complex128)

    def angle(v, sel=slice(None)):
        return np.arctan2(_dot(v, e2[sel]), _dot(v, e1[sel]))

    tgt = np.zeros(n, np.complex128)
    lam = np.zeros(n)
    if curv and lv.Kdir is not None and lv.Kw is not None:
        lam = curv * lv.Kw * np.bincount(np.concatenate([i, j]), np.concatenate([w, w]), n)
        tgt = np.exp(4j * angle(lv.Kdir))
    A = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    A = A + coo_matrix((lam.astype(np.complex128), (np.arange(n), np.arange(n))), shape=(n, n)).tocsr()
    b = lam * tgt
    fixed = lv.crease & ~lv.corner
    u = np.zeros(n, np.complex128)
    u[fixed] = np.exp(4j * angle(lv.T[fixed], fixed))
    free = np.nonzero(~fixed)[0]
    if not fixed.any() and not lam.any():  # nothing to align to: any smooth field (small random pull)
        rng = np.random.default_rng(0)
        lam = 1e-3 * np.ones(n)
        b = lam * np.exp(1j * rng.uniform(0, 2 * np.pi, n))
        A = A + coo_matrix((lam.astype(np.complex128), (np.arange(n), np.arange(n))), shape=(n, n)).tocsr()
    if len(free):
        Aff = A[free][:, free]
        rhs = b[free] - A[free][:, np.nonzero(fixed)[0]] @ u[fixed]
        Aff = (
            Aff
            + coo_matrix(
                (np.full(len(free), 1e-9 * max(float(w.mean()), 1e-30)), (np.arange(len(free)), np.arange(len(free)))),
                shape=Aff.shape,
            ).tocsr()
        )
        u[free] = spsolve(Aff.tocsc(), rhs)
    th = np.angle(u) / 4
    return _unit(e1 * np.cos(th)[:, None] + e2 * np.sin(th)[:, None])


# -- size field (conformal scale) ----------------------------------------------------------------------------------
def _wrap4(a: np.ndarray) -> np.ndarray:
    """Angles wrapped to (-pi/4, pi/4]: a cross field turns by quarter turns for free."""
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


def scale_field(lv: Level, Q: np.ndarray, clamp: float = 0.8) -> np.ndarray:
    """log of the quad size per vertex that makes the cross field integrable where it can be: a frame field
    e^phi R(theta) is the gradient of a map when grad(phi) is grad(theta) turned a quarter turn, so phi is
    theta's harmonic conjugate (a conformal map). On a ring that is log(radius): quads keep their count round a
    revolved part instead of shedding a 3-5 vertex pair every time the circumference loses a quad. Least squares
    over the graph, clamped to +-``clamp`` (about 2.2x either way) around the singularities, mean zero."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    n = len(lv.V)
    e1, e2 = _frames(lv.N)
    i, j = np.concatenate([lv.E[:, 0], lv.E[:, 1]]), np.concatenate([lv.E[:, 1], lv.E[:, 0]])
    w = np.concatenate([lv.w, lv.w])
    th_i = np.arctan2(_dot(Q[i], e2[i]), _dot(Q[i], e1[i]))
    qj = _transport(Q[j], lv.N[j], lv.N[i])
    th_j = np.arctan2(_dot(qj, e2[i]), _dot(qj, e1[i]))
    dth = _wrap4(th_j - th_i)
    d = lv.V[j] - lv.V[i]
    dx, dy = _dot(d, e1[i]), _dot(d, e2[i])
    # grad theta per vertex: 2x2 least squares over its edges
    a11 = np.bincount(i, w * dx * dx, n) + 1e-12
    a12 = np.bincount(i, w * dx * dy, n)
    a22 = np.bincount(i, w * dy * dy, n) + 1e-12
    b1 = np.bincount(i, w * dx * dth, n)
    b2 = np.bincount(i, w * dy * dth, n)
    det = a11 * a22 - a12 * a12
    gx = (a22 * b1 - a12 * b2) / np.where(np.abs(det) > 1e-30, det, 1e-30)
    gy = (a11 * b2 - a12 * b1) / np.where(np.abs(det) > 1e-30, det, 1e-30)
    # target change of phi along each edge: (J grad theta) . d, from both ends
    G = -gy[i] * dx + gx[i] * dy
    # (j's estimate along the same edge, in j's frame)
    dxj, dyj = _dot(d, e1[j]), _dot(d, e2[j])
    G = 0.5 * (G + (-gy[j] * dxj + gx[j] * dyj))
    L = coo_matrix((np.concatenate([w, -w]), (np.concatenate([i, i]), np.concatenate([i, j]))), shape=(n, n)).tocsr()
    eps = 1e-6 * float(w.mean())
    L = L + coo_matrix((np.full(n, eps), (np.arange(n), np.arange(n))), shape=(n, n)).tocsr()
    rhs = np.bincount(i, w * G, n)  # sign: phi grows with the radius on a ring (checked on the knob)
    phi = spsolve(L.tocsc(), rhs)
    a = lv.area
    phi -= float((phi * a).sum() / a.sum())
    lo, hi = np.percentile(phi, [2, 98])
    phi = np.clip(phi, max(lo, -clamp), min(hi, clamp))
    return phi - float((phi * a).sum() / a.sum())


# -- solving ------------------------------------------------------------------------------------------------------
def _prolong(fine: Level, coarse: Level, X: np.ndarray) -> np.ndarray:
    # parent of each fine vertex: the coarse cluster of its first dense member
    first = np.full(len(fine.V), -1, np.int64)
    first[fine.members[::-1]] = np.arange(len(fine.members))[::-1]
    return X[coarse.members[first]]


def solve(
    levels: list[Level],
    edge: float,
    model=None,
    iters: int = 30,
    seed: int = 0,
    curv: float = 0.1,
    conformal: float = 1.0,
):
    """Cross field Q, position field O and the quad size S per vertex on the finest level."""
    rng = np.random.default_rng(seed)
    graphs = [_Graph(lv, seed) for lv in levels]
    _curvature(levels[0], model)
    first0 = np.full(len(levels[0].V), -1, np.int64)
    first0[levels[0].members[::-1]] = np.arange(len(levels[0].members))[::-1]
    Q = orient_global(levels[0], curv)
    for _ in range(max(iters // 6, 2)):  # a few extrinsic sweeps polish it across creases
        _orient_sweep(levels[0], graphs[0], Q)
    # positions run coarse to fine too: each level's orientation is the finest field averaged into it
    Qs = [Q]
    for c in levels[1:]:
        par = c.members[first0]
        ref = np.zeros((len(c.V), 3))
        ref[par[::-1]] = Q[::-1]
        al = _orient_compat(ref[par], c.N[par], Q, levels[0].N)
        Qc = _unit(_tangent(_bincount3(par, al * levels[0].area[:, None], len(c.V)), c.N))
        _pin_orient(c, Qc)
        Qs.append(Qc)
    # quad size per vertex: the conformal scale (if asked), the area-weighted count kept
    f0 = levels[0]
    phi = conformal * scale_field(f0, Q) if conformal else np.zeros(len(f0.V))
    k = float(np.sqrt((f0.area * np.exp(-2 * phi)).sum() / f0.area.sum()))
    S0 = edge * k * np.exp(phi)
    Ss = [S0]
    for c in levels[1:]:
        par = c.members[first0]
        Ss.append(
            np.exp(
                np.bincount(par, f0.area * np.log(S0), len(c.V))
                / np.maximum(np.bincount(par, f0.area, len(c.V)), 1e-30)
            )
        )
    top = levels[-1]
    O = top.V + _tangent(rng.normal(size=top.V.shape), top.N) * (0.5 * edge)
    _pin_pos(top, Qs[-1], O, np.arange(len(top.V)), Ss[-1])
    for li in range(len(levels) - 1, -1, -1):
        lv = levels[li]
        if li < len(levels) - 1:
            O = _prolong(lv, levels[li + 1], O)
            O = O - lv.N * _dot(lv.N, O - lv.V)[:, None]
            O = _round4(O, Qs[li], np.cross(lv.N, Qs[li]), lv.V, Ss[li])
            _pin_pos(lv, Qs[li], O, np.arange(len(lv.V)), Ss[li])
        _pos_sweeps(lv, graphs[li], Qs[li], O, Ss[li], iters)
    return Q, O, S0


# -- extraction -----------------------------------------------------------------------------------------------------
@dataclass
class Graph2:
    """The extracted vertex graph before faces."""

    V: np.ndarray  # (n, 3)
    N: np.ndarray  # (n, 3)
    Q: np.ndarray  # (n, 3)
    crease: np.ndarray  # (n,) bool
    corner: np.ndarray  # (n,) bool
    E: np.ndarray  # (e, 2)


def extract_graph(lv: Level, Q: np.ndarray, O: np.ndarray, S: np.ndarray) -> Graph2:
    i, j = lv.E[:, 0], lv.E[:, 1]
    b0, b1, i0, i1, err = _pos_compat(lv.V[i], lv.N[i], Q[i], O[i], lv.V[j], lv.N[j], Q[j], O[j], S[i], S[j])
    diff = (i0 - i1).astype(np.int64)
    ad = np.abs(diff).sum(1)
    # one lattice point, not a slip
    same = (ad == 0) & (np.linalg.norm(O[i] - O[j], axis=1) < 0.3 * np.minimum(S[i], S[j]))
    lab = _components(len(lv.V), lv.E[same])
    _, lab = np.unique(lab, return_inverse=True)
    n = int(np.max(lab)) + 1
    a = lv.area
    sa = np.bincount(lab, a, n)
    # cluster position: area-weighted mean of the lattice points (corners and creases pull it to themselves)
    P = _bincount3(lab, O * a[:, None], n) / sa[:, None]
    Nn = _unit(_bincount3(lab, lv.N * a[:, None], n))
    ref = np.zeros((n, 3))
    ref[lab[::-1]] = Q[::-1]
    Qn = _unit(_tangent(_bincount3(lab, _orient_compat(ref[lab], lv.N, Q, lv.N) * a[:, None], n), Nn))
    crease = np.bincount(lab, lv.crease, n) > 0
    corner = np.bincount(lab, lv.corner, n) > 0
    e = lab[lv.E[ad == 1]]
    e = np.sort(e[e[:, 0] != e[:, 1]], 1)
    E = np.unique(e, axis=0) if len(e) else np.zeros((0, 2), np.int64)
    return Graph2(P, Nn, Qn, crease, corner, E)


def _prune(g: Graph2) -> Graph2:
    """Drop vertices with fewer than two edges, repeatedly, and renumber."""
    E = g.E
    alive = np.ones(len(g.V), bool)
    while True:
        deg = np.bincount(E.ravel(), minlength=len(g.V)) if len(E) else np.zeros(len(g.V), np.int64)
        dead = alive & (deg < 2)
        if not dead.any():
            break
        alive &= ~dead
        E = E[alive[E[:, 0]] & alive[E[:, 1]]]
    keep = np.nonzero(alive)[0]
    remap = np.full(len(g.V), -1, np.int64)
    remap[keep] = np.arange(len(keep))
    return Graph2(g.V[keep], g.N[keep], g.Q[keep], g.crease[keep], g.corner[keep], remap[E])


def extract_faces(g: Graph2) -> list[np.ndarray]:
    """Faces as the cycles of the graph, walked with each vertex's neighbours sorted around its normal."""
    n = len(g.V)
    src = np.concatenate([g.E[:, 0], g.E[:, 1]])
    dst = np.concatenate([g.E[:, 1], g.E[:, 0]])
    d = g.V[dst] - g.V[src]
    q = g.Q[src]
    t = np.cross(g.N[src], q)
    ang = np.arctan2(_dot(d, t), _dot(d, q))
    order = np.lexsort((ang, src))
    src, dst = src[order], dst[order]
    m = len(src)
    start = np.searchsorted(src, np.arange(n))
    deg = np.bincount(src, minlength=n)
    pos = np.arange(m) - start[src]  # rank of each half-edge around its source
    key = src * n + dst
    ko = np.argsort(key)
    rev = ko[np.searchsorted(key[ko], dst * n + src)]  # the reverse half-edge (dst -> src)
    # next(u->v) = v -> the neighbour before u around v (clockwise step): face on the left, wound like the normal
    r = rev  # half-edge v->u, at rank pos[r] around v
    prv = start[dst] + (pos[r] - 1) % np.maximum(deg[dst], 1)
    nxt = prv
    seen = np.zeros(m, bool)
    faces = []
    for h0 in range(m):
        if seen[h0]:
            continue
        f = []
        h = h0
        while not seen[h]:
            seen[h] = True
            f.append(src[h])
            h = nxt[h]
            if len(f) > 64:
                break
        faces.append(np.asarray(f, np.int64))
    return faces


# -- cleanup --------------------------------------------------------------------------------------------------------
def _corner_cos(P: np.ndarray, f) -> np.ndarray:
    """|cos| of each corner angle of polygon ``f`` (0 is a right angle)."""
    a = P[np.roll(f, 1)] - P[f]
    b = P[np.roll(f, -1)] - P[f]
    return np.abs(_dot(_unit(a), _unit(b)))


def _quad_cost(P: np.ndarray, f) -> float:
    return float(_corner_cos(P, np.asarray(f)).max())


def _split(P: np.ndarray, f: list) -> list[list]:
    """A polygon as quads (and one triangle when it has an odd number of sides), cutting off the best-shaped
    quad (or, for odd polygons, triangle) each time."""
    f = list(f)
    out = []
    while len(f) > 4:
        k = len(f)
        best, bi = 9.0, 0
        cut = 3
        tri = k % 2 == 1
        for i in range(k):
            if tri:
                piece = [f[i], f[(i + 1) % k], f[(i + 2) % k]]
                rest = [f[(i + 2 + r) % k] for r in range(k - 1)]
                c = float(np.abs(_corner_cos(P, np.asarray(piece)) - 0.5).max()) + 0.5 * _quad_cost(P, rest[:4])
            else:
                piece = [f[(i + r) % k] for r in range(cut + 1)]
                rest = [f[(i + cut + r) % k] for r in range(k - cut + 1)]
                c = _quad_cost(P, piece)
            if c < best:
                best, bi = c, i
        i = bi
        if tri:
            out.append([f[i], f[(i + 1) % k], f[(i + 2) % k]])
            f = [f[(i + 2 + r) % k] for r in range(k - 1)]
        else:
            out.append([f[(i + r) % k] for r in range(cut + 1)])
            f = [f[(i + cut + r) % k] for r in range(k - cut + 1)]
    out.append(f)
    return out


def _edge_faces(faces: list) -> dict:
    ef: dict = {}
    for fi, f in enumerate(faces):
        if f is None:
            continue
        k = len(f)
        for a in range(k):
            u, v = f[a], f[(a + 1) % k]
            ef.setdefault((min(u, v), max(u, v)), []).append(fi)
    return ef


def _merge(f: list, g: list, u: int, v: int) -> list | None:
    """Faces f and g joined across their shared edge (u, v); None if they share more than that edge."""
    k, m = len(f), len(g)
    i = next((a for a in range(k) if {f[a], f[(a + 1) % k]} == {u, v}), None)
    j = next((b for b in range(m) if {g[b], g[(b + 1) % m]} == {u, v}), None)
    if i is None or j is None or len(set(f) & set(g)) != 2:
        return None
    a = [f[(i + 1 + r) % k] for r in range(k)]  # starts after the edge, ends at its first vertex
    b = [g[(j + 1 + r) % m] for r in range(m)]
    return a[:-1] + b[:-1]


def _face_normal(P, f):
    f = np.asarray(f)
    c = P[f].mean(0)
    return _unit(np.cross(P[f] - c, P[np.roll(f, -1)] - c).sum(0))


def _face_normals(P: np.ndarray, F: np.ndarray) -> np.ndarray:
    """``_face_normal`` of every face of ``F`` ((m, 4), -1 in the last column for a triangle)."""
    out = np.zeros((len(F), 3))
    for k in (3, 4):
        m = (F[:, 3] >= 0) == (k == 4)
        c = P[F[m, :k]]
        c = c - c.mean(1, keepdims=True)
        out[m] = _unit(np.cross(c, np.roll(c, -1, 1)).sum(1))
    return out


def _simple_loops(f: list) -> list[list]:
    """A face walk that passes a vertex twice (a twist in the lattice) cut there into simple loops; loops under
    three vertices, and pairs of loops that cancel (the same cycle both ways), go."""
    if len(set(f)) == len(f):  # nearly every face
        return [f] if len(f) >= 3 else []
    todo, out = [f], []
    while todo:
        g = todo.pop()
        seen: dict = {}
        cut = None
        for k, v in enumerate(g):
            if v in seen:
                cut = (seen[v], k)
                break
            seen[v] = k
        if cut is None:
            if len(g) >= 3:
                out.append(g)
            continue
        i, j = cut
        todo += [g[i:j], g[j:] + g[:i]]
    return _drop_folds(out)


def cleanup(P: np.ndarray, faces: list, crease_cos: float = np.cos(np.radians(CREASE_ANGLE))) -> list[list]:
    """Doublets removed, odd faces paired and every face split into quads and triangles."""
    faces = [g for f in faces for g in _simple_loops(list(map(int, f)))]
    for _ in range(4):  # doublets: a vertex with two edges sits between the same two faces
        ef = _edge_faces(faces)
        nb: dict = {}
        for u, v in ef:
            nb.setdefault(u, set()).add(v)
            nb.setdefault(v, set()).add(u)
        done = False
        dead = set()
        for v, ns in nb.items():
            if len(ns) != 2:
                continue
            a, b = ns
            fs = ef.get((min(a, v), max(a, v)), [])
            if len(fs) != 2 or fs[0] in dead or fs[1] in dead:
                continue
            g = _merge(faces[fs[0]], faces[fs[1]], min(a, v), max(a, v))
            if g is None:
                continue
            g = [x for x in g if x != v]
            faces[fs[0]] = g
            faces[fs[1]] = None
            dead |= set(fs)
            done = True
        faces = [f for f in faces if f is not None and len(f) >= 3]
        if not done:
            break
    # odd faces next to each other: merge (across smooth edges) and re-split, best pairs first
    ef = _edge_faces(faces)
    normals = {i: _face_normal(P, f) for i, f in enumerate(faces) if len(f) % 2}
    cand = []
    for (u, v), fs in ef.items():
        if len(fs) != 2:
            continue
        f, g = fs
        if len(faces[f]) % 2 and len(faces[g]) % 2 and float(normals[f] @ normals[g]) > crease_cos:
            m = _merge(faces[f], faces[g], u, v)
            if m is None or len(m) > 8:
                continue
            parts = _split(P, m)
            cand.append((max(_quad_cost(P, p) for p in parts), f, g, parts))
    cand.sort(key=lambda c: c[0])
    used = set()
    out_extra = []
    for cost, f, g, parts in cand:
        if f in used or g in used or cost > 0.75:
            continue
        used |= {f, g}
        out_extra += parts
    out = [f for i, f in enumerate(faces) if i not in used] + out_extra
    res = []
    for f in out:
        res += _split(P, f) if len(f) > 4 else [f]
    return _drop_folds(res)


def _drop_folds(faces: list) -> list:
    """A face and the same face backwards (a fold where the lattice doubled back) cover nothing: both go."""
    canon: dict = {}
    for n, f in enumerate(faces):
        r = f.index(min(f))
        canon.setdefault(tuple(f[r:] + f[:r]), []).append(n)
    drop = set()
    for k, ns in canon.items():
        rev = list(reversed(k))
        r = rev.index(min(rev))
        mates = [m for m in canon.get(tuple(rev[r:] + rev[:r]), []) if m not in drop]
        for n in ns:
            if n in drop:
                continue
            m = next((x for x in mates if x != n and x not in drop), None)
            if m is not None:
                drop |= {n, m}
    return [f for n, f in enumerate(faces) if n not in drop] if drop else faces


def _ekey(u: int, v: int) -> tuple:
    return (u, v) if u < v else (v, u)


class _Faces:
    """Polygons with an edge -> faces map kept up to date as faces change."""

    def __init__(self, faces: list):
        self.f: list = [list(x) for x in faces]  # a face, or None once it is gone
        self.ef: dict = {}
        for i, x in enumerate(self.f):
            self._add(i, x)

    def _add(self, i, x):
        k = len(x)
        for a in range(k):
            self.ef.setdefault(_ekey(x[a], x[(a + 1) % k]), set()).add(i)

    def _remove(self, i, x):
        k = len(x)
        for a in range(k):
            e = _ekey(x[a], x[(a + 1) % k])
            s = self.ef.get(e)
            if s is not None:
                s.discard(i)
                if not s:
                    del self.ef[e]

    def set(self, i, x):
        if self.f[i] is not None:
            self._remove(i, self.f[i])
        self.f[i] = list(x) if x is not None else None
        if x is not None:
            self._add(i, self.f[i])

    def add(self, x) -> int:
        self.f.append(list(x))
        self._add(len(self.f) - 1, self.f[-1])
        return len(self.f) - 1

    def shared(self, i, j):
        x = self.f[i]
        k = len(x)
        for a in range(k):
            e = _ekey(x[a], x[(a + 1) % k])
            if j in self.ef.get(e, ()):
                return e
        return None

    def neighbours(self, i):
        x = self.f[i]
        k = len(x)
        for a in range(k):
            e = _ekey(x[a], x[(a + 1) % k])
            for j in self.ef.get(e, ()):
                if j != i:
                    yield j, e

    def alive(self) -> list:
        return [x for x in self.f if x is not None]


def pair_triangles(P: np.ndarray, faces: list, sharp: set, reach: int = 12) -> list:
    """Triangles moved towards each other through strips of quads and joined into quads. A triangle steps into
    the next quad on the way (the two make a pentagon, split again so the triangle sits on the far side); two
    triangles that meet become one quad. Paths never cross ``sharp`` edges, so creases stay edge loops."""
    from collections import deque

    fs = _Faces(faces)
    tris = [i for i, x in enumerate(fs.f) if len(x) == 3]
    tri_set = set(tris)
    done: set = set()
    for t0 in tris:
        if t0 in done or fs.f[t0] is None or len(fs.f[t0]) != 3:
            continue
        # breadth-first through quads to the nearest other triangle
        prev = {t0: None}
        q = deque([(t0, 0)])
        goal = None
        while q and goal is None:
            i, dpt = q.popleft()
            if dpt >= reach:
                continue
            for j, e in fs.neighbours(i):
                if j in prev or e in sharp or fs.f[j] is None:
                    continue
                prev[j] = i
                if j in tri_set and j not in done and len(fs.f[j]) == 3:
                    goal = j
                    break
                if len(fs.f[j]) == 4:
                    q.append((j, dpt + 1))
        if goal is None:
            continue
        path: list[int] = [goal]
        while (back := prev[path[-1]]) is not None:
            path.append(back)
        path = path[::-1]  # t0, quads..., goal
        saved = [(i, fs.f[i]) for i in path]
        tri = t0
        ok = True
        for k in range(1, len(path) - 1):
            x, y = path[k], path[k + 1]
            e = fs.shared(tri, x)
            e2 = fs.shared(x, y)
            if e is None or e2 is None or e2 == e:
                ok = False
                break
            pent = _merge(fs.f[tri], fs.f[x], *e)
            if pent is None or len(pent) != 5:
                ok = False
                break
            # the triangle must hold e2: three consecutive pentagon vertices with e2 as one side
            best = None
            for a in range(5):
                t = [pent[a], pent[(a + 1) % 5], pent[(a + 2) % 5]]
                es = {_ekey(t[0], t[1]), _ekey(t[1], t[2])}
                if e2 not in es:
                    continue
                quad = [pent[(a + 2 + r) % 5] for r in range(4)]
                if _ekey(t[0], t[2]) in fs.ef:  # the new diagonal is an edge already: it would be doubled
                    continue
                c = _quad_cost(P, quad)
                if best is None or c < best[0]:
                    best = (c, t, quad)
            if best is None:
                ok = False
                break
            fs.set(tri, best[2])
            fs.set(x, best[1])
            tri = x
        e = fs.shared(tri, goal) if ok else None
        quad = _merge(fs.f[tri], fs.f[goal], *e) if e is not None else None
        if quad is None or len(quad) != 4:
            for i, x in saved:  # put the strip back as it was
                fs.set(i, x)
            continue
        fs.set(tri, quad)
        fs.set(goal, None)
        done |= {t0, goal, tri}
    return fs.alive()


def collapse_bad(
    P: np.ndarray,
    faces: list,
    grad: np.ndarray,
    pin: np.ndarray,
    min_angle: float = 12.0,
    rounds: int = 3,
    hard: np.ndarray | None = None,
) -> tuple[np.ndarray, list]:
    """Faces that face backwards, or have a corner sharper than ``min_angle`` degrees, lose their shortest edge
    (its two vertices merge; a pinned vertex stays where it is, two pinned ones merge only if neither is
    ``hard``, e.g. two crease vertices but not two corners). ``grad``: the surface gradient per vertex."""
    P = P.copy()
    hard = np.zeros(len(P), bool) if hard is None else hard
    rank = pin.astype(int) + hard.astype(int)
    cmin = np.cos(np.radians(min_angle))
    for _ in range(rounds):
        Fa = _as_array(faces)
        bad = np.nonzero(_flipped(P, Fa, grad) | _sharp_corner(P, Fa, cmin))[0].tolist()
        if not bad:
            break
        target = np.arange(len(P))
        locked = np.zeros(len(P), bool)
        for i in bad:
            f = faces[i]
            k = len(f)
            ls = [(float(np.linalg.norm(P[f[a]] - P[f[(a + 1) % k]])), f[a], f[(a + 1) % k]) for a in range(k)]
            ls.sort()
            for _, u, v in ls:
                if locked[u] or locked[v] or (hard[u] and hard[v]):
                    continue
                keep, drop = (u, v) if rank[u] >= rank[v] else (v, u)
                if not pin[keep] or (rank[u] == rank[v] and not hard[keep]):
                    P[keep] = 0.5 * (P[u] + P[v])
                target[drop] = keep
                locked[u] = locked[v] = True
                break
        out = []
        for f in faces:
            g = [int(target[x]) for x in f]
            h = [x for a, x in enumerate(g) if x != g[a - 1]]
            if len(h) >= 3 and len(set(h)) == len(h):
                out.append(h)
        # two faces left on the same vertices fold onto each other: drop both
        seen: dict = {}
        for idx, f in enumerate(out):
            seen.setdefault(tuple(sorted(f)), []).append(idx)
        dup = {i for v in seen.values() if len(v) > 1 for i in v}
        faces = [f for i, f in enumerate(out) if i not in dup]
    return P, faces


# -- fitting onto the surface ---------------------------------------------------------------------------------------
class _Creases:
    """The dense crease vertices' lines (each crease vertex sits where its cell's two planes meet; the line runs
    along both), for snapping points onto the nearest crease, and the corners."""

    def __init__(self, d: Dense):
        from scipy.spatial import KDTree

        sel = d.on_crease & ~d.corner
        self.P, self.T = d.V[sel], d.T[sel]
        self.reach = d.cell
        self.tree = KDTree(self.P) if len(self.P) else None
        self.corners = d.V[d.corner]
        self.ctree = KDTree(self.corners) if len(self.corners) else None

    def snap(self, p: np.ndarray, k: int = 6):
        """Closest points on the crease lines (each clipped to a cell either side of its vertex), their
        distances and the crease directions there."""
        if self.tree is None or not len(p):
            return p.copy(), np.full(len(p), np.inf), np.zeros_like(p)
        k = min(k, len(self.P))
        _, idx = self.tree.query(p, k)
        idx = idx.reshape(len(p), -1)
        a, t = self.P[idx], self.T[idx]
        s = np.clip(_dot(p[:, None] - a, t), -self.reach, self.reach)
        c = a + t * s[..., None]
        dist = np.linalg.norm(c - p[:, None], axis=-1)
        j = np.argmin(dist, 1)
        r = np.arange(len(p))
        return c[r, j], dist[r, j], t[r, j]


def _project(fn, P: np.ndarray, steps: int = 3) -> np.ndarray:
    """Newton steps onto the zero surface of ``fn`` (``distance``, ``gradient``)."""
    for _ in range(steps):
        d = np.asarray(fn.distance(P), np.float64).reshape(-1)
        g = np.asarray(fn.gradient(P), np.float64).reshape(-1, 3)
        P = P - g * (d / np.maximum(_dot(g, g), 1e-30))[:, None]
    return P


def _neighbours(faces: list, n: int):
    """Vertex adjacency (edges) as CSR arrays."""
    e = []
    for f in faces:
        k = len(f)
        for a in range(k):
            e.append((f[a], f[(a + 1) % k]))
    e = np.asarray(e, np.int64)
    e = np.unique(np.sort(e, 1), axis=0)
    return e


def fit(
    P: np.ndarray,
    faces: list,
    crease: np.ndarray,
    corner: np.ndarray,
    cr: _Creases,
    fn,
    edge: float,
    iters: int = 10,
    snap_tol: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertices relaxed (tangential umbrella) and put back on the surface; crease vertices slide on the
    creases and corners stay on the corners. Returns (P, on crease, corner)."""
    P = _project(fn, P.copy())
    n = len(P)
    E = _neighbours(faces, n)
    # which vertices really sit on a crease: flagged by extraction and within snap_tol * edge of one
    c, dist, _ = cr.snap(P)
    on = crease & (dist < snap_tol * edge)
    P[on] = c[on]
    cor = corner & on
    if cr.ctree is not None and cor.any():
        dd, ci = cr.ctree.query(P[cor])
        ok = dd < snap_tol * edge
        idx = np.nonzero(cor)[0]
        P[idx[ok]] = cr.corners[ci[ok]]
        cor[idx[~ok]] = False
    deg = np.bincount(E.ravel(), minlength=n).astype(np.float64)
    # parallelogram rule on quads: a vertex v of quad (v, a, c, b) wants to sit at a + b - c, which keeps grid
    # lines straight and lets quad sizes change smoothly (the umbrella average alone bends lines near irregular
    # vertices); the two are blended
    quads = np.asarray([f for f in faces if len(f) == 4], np.int64).reshape(-1, 4)
    pv = np.concatenate([quads[:, k] for k in range(4)])
    pa = np.concatenate([quads[:, (k + 1) % 4] for k in range(4)])
    pc = np.concatenate([quads[:, (k + 2) % 4] for k in range(4)])
    pb = np.concatenate([quads[:, (k + 3) % 4] for k in range(4)])
    pcount = np.bincount(pv, minlength=n).astype(np.float64)
    Fa = _as_array(faces)
    for _ in range(iters):
        avg = _bincount3(E[:, 0], P[E[:, 1]], n) + _bincount3(E[:, 1], P[E[:, 0]], n)
        avg /= np.maximum(deg, 1)[:, None]
        if len(pv):
            par = _bincount3(pv, P[pa] + P[pb] - P[pc], n) / np.maximum(pcount, 1)[:, None]
            reg = (pcount == 4) & (deg == 4)
            avg = np.where(reg[:, None], 0.7 * par + 0.3 * avg, avg)
        nrm = _unit(np.asarray(fn.gradient(P), np.float64))
        step = _tangent(0.5 * (avg - P), nrm)
        Pn = P + step
        Pn = _project(fn, Pn, 2)
        if on.any():
            c, _, t = cr.snap(P[on])
            s2 = step[on]
            Pc = P[on] + t * _dot(s2, t)[:, None]
            c2, _, _ = cr.snap(Pc)
            Pn[on] = c2
        Pn[cor] = P[cor]
        # a step that folds a face over is taken back for that face's vertices
        bad = _folded(Pn, Fa, nrm) & ~_folded(P, Fa, nrm)
        if bad.any():
            back = np.unique(Fa[bad][Fa[bad] >= 0])
            Pn[back] = P[back]
        P = Pn
    return P, on, cor


def _sharp_corner(P: np.ndarray, Fa: np.ndarray, cmin: float) -> np.ndarray:
    """Faces (padded) with a corner whose cosine is over ``cmin`` (a needle)."""
    tri = Fa[:, 3] < 0
    out = np.zeros(len(Fa), bool)
    for k in range(4):
        cur = np.where(tri & (k == 3), Fa[:, 0], Fa[:, k])
        prv = np.where(tri & (k == 0), Fa[:, 2], Fa[:, (k - 1) % 4])
        nxt = np.where(tri & (k == 2), Fa[:, 0], Fa[:, (k + 1) % 4])
        c = _dot(_unit(P[prv] - P[cur]), _unit(P[nxt] - P[cur]))
        out |= (c > cmin) & ~(tri & (k == 3))
    return out


def _needles(P: np.ndarray, polys: list, min_angle: float = 5.0) -> bool:
    """Whether any face has a corner under ``min_angle`` degrees."""
    return bool(_sharp_corner(P, _as_array(polys), np.cos(np.radians(min_angle))).any())


def _flipped(P: np.ndarray, Fa: np.ndarray, nrm: np.ndarray) -> np.ndarray:
    """Faces (padded) whose normal (diagonals' cross product; a triangle's own) faces against the surface."""
    tri = Fa[:, 3] < 0
    f3 = np.where(tri, Fa[:, 0], Fa[:, 3])
    a, b, c, d = P[Fa[:, 0]], P[Fa[:, 1]], P[Fa[:, 2]], P[f3]
    n = np.where(tri[:, None], np.cross(b - a, c - a), np.cross(c - a, d - b))
    g = nrm[Fa[:, 0]] + nrm[Fa[:, 1]] + nrm[Fa[:, 2]] + np.where(tri[:, None], 0, nrm[f3])
    return _dot(n, g) <= 0


def _folded(P: np.ndarray, Fa: np.ndarray, nrm: np.ndarray) -> np.ndarray:
    """Faces (padded (m, 4), -1 for a triangle's fourth corner) whose corners turn against the surface normal
    or whose area vanishes."""
    f3 = np.where(Fa[:, 3] >= 0, Fa[:, 3], Fa[:, 0])
    c = [P[Fa[:, 0]], P[Fa[:, 1]], P[Fa[:, 2]], P[f3]]
    nn = nrm[Fa[:, 0]] + nrm[Fa[:, 1]] + nrm[Fa[:, 2]] + nrm[f3]
    out = np.zeros(len(Fa), bool)
    tri = Fa[:, 3] < 0
    for k in range(4):
        a, b, d = c[(k - 1) % 4], c[k], c[(k + 1) % 4]
        cr = _dot(np.cross(b - a, d - b), nn)
        out |= (cr <= 0) & ~(tri & (k == 3))
    return out


def _thin_features(d: Dense, width: float) -> bool:
    """Whether two creases run side by side (parallel tangents) less than ``width`` apart somewhere: a groove's
    or a rib's two walls. Neighbours along the same crease are not counted (their offset is along it)."""
    from scipy.spatial import KDTree

    sel = np.nonzero(d.on_crease & ~d.corner)[0]
    if len(sel) < 2:
        return False
    P, T = d.V[sel], d.T[sel]
    pairs = KDTree(P).query_pairs(width, output_type="ndarray")
    if not len(pairs):
        return False
    a, b = pairs[:, 0], pairs[:, 1]
    par = np.abs(_dot(T[a], T[b])) > 0.9
    off = P[b] - P[a]
    perp = np.linalg.norm(off - T[a] * _dot(off, T[a])[:, None], axis=1)
    hits = par & (perp > 2.5 * d.cell) & (perp < width)
    # more than a stray pair: a real stretch of side-by-side crease
    return int(np.unique(a[hits]).size) > 0.02 * len(sel)


def _settle(
    P, polys, on, cor, cr, fn, edge, fit_first: bool = True, crease_cos: float = np.cos(np.radians(CREASE_ANGLE))
):
    """Relax onto the surface, then collapse whatever is still folded or needle-thin and settle locally."""
    if fit_first:
        P, on, cor = fit(P, polys, on, cor, cr, fn, edge, iters=6)
    for _ in range(3):
        grad = _unit(np.asarray(fn.gradient(P), np.float64))
        if not _flipped(P, _as_array(polys), grad).any() and not _needles(P, polys):
            break
        P, polys = collapse_bad(P, polys, grad, on | cor, rounds=1, hard=cor)
        polys = cleanup(P, polys, crease_cos)
        P, on, cor, polys = _compact(P, polys, on, cor)
        P, on, cor = fit(P, polys, on, cor, cr, fn, edge, iters=2)
    return P, on, cor, polys


def _subdivide(P, polys, on, cor, cr):
    """Each n-sided face split into n quads around its centre, through its edges' midpoints. A midpoint of an
    edge along a crease goes onto the crease (and stays a crease vertex)."""
    E = _neighbours(polys, len(P))
    key = {(int(a), int(b)): k for k, (a, b) in enumerate(E)}
    mid = 0.5 * (P[E[:, 0]] + P[E[:, 1]])
    m_on = on[E[:, 0]] & on[E[:, 1]]
    if m_on.any():
        c, dist, _ = cr.snap(mid[m_on])
        ok = dist < 0.25 * np.linalg.norm(P[E[m_on, 0]] - P[E[m_on, 1]], axis=1)
        idx = np.nonzero(m_on)[0]
        mid[idx[ok]] = c[ok]
        m_on[idx[~ok]] = False
    n0, ne = len(P), len(E)
    ctr = np.stack([P[np.asarray(f)].mean(0) for f in polys])
    out = []
    for fi, f in enumerate(polys):
        k = len(f)
        ms = [n0 + key[_ekey(f[a], f[(a + 1) % k])] for a in range(k)]
        c = n0 + ne + fi
        for a in range(k):
            out.append([f[a], ms[a], c, ms[a - 1]])
    P2 = np.concatenate([P, mid, ctr])
    on2 = np.concatenate([on, m_on, np.zeros(len(polys), bool)])
    cor2 = np.concatenate([cor, np.zeros(ne + len(polys), bool)])
    return P2, on2, cor2, out


# -- result ---------------------------------------------------------------------------------------------------------
@dataclass
class QuadMesh:
    """Quads (and a few triangles, ``F[:, 3] == -1``) wound outwards."""

    V: np.ndarray  # (n, 3)
    F: np.ndarray  # (m, 4) int64, -1 in the last column for a triangle
    N: np.ndarray  # (n, 3) unit normals
    sharp: np.ndarray  # (k, 2) the mesh edges on creases
    edge: float  # the target edge length
    shape: np.ndarray | None = None  # (m,) shape id per face (with a model)
    uv: np.ndarray | None = None  # (m, 4, 2) per face corner
    chart: np.ndarray | None = None  # (m,) UV chart per face
    stats: dict = field(default_factory=dict)

    def polys(self) -> list[np.ndarray]:
        return [f[f >= 0] for f in self.F]

    def triangles(self) -> np.ndarray:
        q = self.F[self.F[:, 3] >= 0]
        t = self.F[self.F[:, 3] < 0, :3]
        return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]], t]) if len(q) else t


def _compact(P: np.ndarray, polys: list, *flags):
    """Vertices no face uses dropped and the faces renumbered: (P, *flags, polys)."""
    if not polys:
        raise ValueError("no faces left: raise the resolution or lower the face count")
    used = np.unique(np.concatenate([np.asarray(f) for f in polys]))
    remap = np.full(len(P), -1, np.int64)
    remap[used] = np.arange(len(used))
    return (P[used], *[f[used] for f in flags], [[int(remap[x]) for x in f] for f in polys])


def _as_array(faces: list) -> np.ndarray:
    F = np.full((len(faces), 4), -1, np.int64)
    for i, f in enumerate(faces):
        F[i, : len(f)] = f
    return F


def remesh(
    store: B.BrickStore,
    model=None,
    *,
    faces: int | None = None,
    edge: float | None = None,
    crease_angle: float = CREASE_ANGLE,
    iters: int = 30,
    seed: int = 0,
    uv: bool = True,
    conformal: float = 1.0,
    subdivide: bool | str = "auto",
    log=None,
) -> QuadMesh:
    """Clean quads for ``store`` (with ``model``, the exact field it was made from, when there is one): about
    ``faces`` quads, or quads of edge length ``edge``. With ``subdivide`` the layout is made at twice the edge
    and split once (each face into quads around a centre point), which leaves all quads and three in four
    vertices regular by construction; without it, at the edge itself, which follows features down to one edge
    wide. ``"auto"`` (the default) subdivides unless two creases run side by side closer than two edges (panel
    grooves, thin ribs), which a layout at twice the edge cannot hold."""
    t0 = time.perf_counter()
    times = {}
    d = dense(store, model, crease_angle)
    area = float(d.area.sum())
    if edge is None:
        edge = float(np.sqrt(area / max(int(faces or 5000), 1)))
    times["dense"] = time.perf_counter() - t0
    final = edge
    if subdivide == "auto":
        # and only when the coarse layout has about 1,000 faces or more: coarser, it can miss a corner outright
        subdivide = area / (2 * edge) ** 2 >= 1000 and not _thin_features(d, 2 * edge)
    if subdivide:
        edge = 2 * edge
    t = time.perf_counter()
    levels = hierarchy(d, edge)
    Q, O, S = solve(levels, edge, model, iters, seed, conformal=conformal)
    times["fields"] = time.perf_counter() - t
    t = time.perf_counter()
    g = _prune(extract_graph(levels[0], Q, O, S))
    polys = extract_faces(g)
    ccos = float(np.cos(np.radians(crease_angle)))
    polys = cleanup(g.V, polys, ccos)
    pin = g.crease | g.corner
    sharp_set = {_ekey(*e) for e in _neighbours(polys, len(g.V)) if pin[e[0]] and pin[e[1]]}
    polys = pair_triangles(g.V, polys, sharp_set)
    P, crease, corner, polys = _compact(g.V, polys, g.crease, g.corner)
    times["extract"] = time.perf_counter() - t
    t = time.perf_counter()
    fn = model if model is not None else store
    cr = _Creases(d)
    P, on, cor = fit(P, polys, crease, corner, cr, fn, edge)
    # faces folded over or with a needle corner lose their shortest edge; then tidy and settle again
    grad = _unit(np.asarray(fn.gradient(P), np.float64))
    P, polys = collapse_bad(P, polys, grad, on | cor, hard=cor)
    polys = cleanup(P, polys, ccos)
    sharp_set = {_ekey(*e) for e in _neighbours(polys, len(P)) if on[e[0]] and on[e[1]]}
    polys = pair_triangles(P, polys, sharp_set)
    P, on, cor, polys = _compact(P, polys, on, cor)
    P, on, cor, polys = _settle(P, polys, on, cor, cr, fn, edge, crease_cos=ccos)
    if subdivide:
        P, on, cor, polys = _subdivide(P, polys, on, cor, cr)
        edge = final
        P, on, cor = fit(P, polys, on, cor, cr, fn, edge, iters=4)
        P, on, cor, polys = _settle(P, polys, on, cor, cr, fn, edge, fit_first=False, crease_cos=ccos)
    F = _as_array(polys)
    Nn = _unit(np.asarray(fn.gradient(P), np.float64))
    E = _neighbours(polys, len(P))
    # sharp: both ends and the midpoint on a crease (by distance, so a short edge whose end lost its crease
    # flag in a collapse still counts)
    _, dv, _ = cr.snap(P)
    near = on | cor | (dv < 0.1 * edge)
    sharp = E[near[E[:, 0]] & near[E[:, 1]]]
    if len(sharp):
        _, dm, _ = cr.snap(0.5 * (P[sharp[:, 0]] + P[sharp[:, 1]]))
        sharp = sharp[dm < 0.1 * edge]
    shape = None
    if model is not None and hasattr(model, "evaluate"):
        c = np.stack([P[F[:, k]] for k in range(3)], 1).mean(1)
        shape = np.asarray(model.evaluate(c)[1], np.int64).reshape(-1)
    times["fit"] = time.perf_counter() - t
    qm = QuadMesh(P, F, Nn.astype(np.float32), sharp, edge, shape)
    if uv:
        t = time.perf_counter()
        unwrap(qm, crease_angle=crease_angle)
        times["uv"] = time.perf_counter() - t
    times["total"] = time.perf_counter() - t0
    qm.stats = {"seconds": times, "dense_vertices": len(d.V), "levels": [len(lv.V) for lv in levels]}
    return qm


# -- the gate's measurements ----------------------------------------------------------------------------------------
GATE = {
    "quads": 0.95,
    "valence4": 0.90,
    "sharp_on_edges": 0.98,
    "distance_p95": 0.002,
    "angles_ok": 0.95,
    "flipped": 0,
    "degenerate": 0,
    "open_edges": 0,
    "uv_stretch_ok": 0.95,
}


def open_edges(polys: list) -> int:
    """Directed edges with no partner running the other way, or used twice: 0 for a closed, consistently wound
    surface (the gate parts are all closed)."""
    if not polys:
        return 0
    e = np.concatenate([np.stack([np.asarray(f), np.roll(np.asarray(f), -1)], 1) for f in polys]).astype(np.int64)
    n = int(np.max(e)) + 1
    k = e[:, 0] * n + e[:, 1]
    u, c = np.unique(k, return_counts=True)
    rev = e[:, 1] * n + e[:, 0]
    return int((c > 1).sum() + (~np.isin(rev, u)).sum())


def quality(
    qm: QuadMesh, model=None, store: B.BrickStore | None = None, crease_angle: float = CREASE_ANGLE, samples: int = 4
) -> dict:
    """The F6 gate's numbers for a result: quad and valence-4 shares, how much of the true sharp-edge length
    lies on mesh edges, distance to the true surface (95th percentile, as a share of the part's largest side),
    corner angles in 60-120 degrees, flipped and degenerate faces, UV stretch within 10%."""
    fn = model if model is not None else store
    V, F = qm.V, qm.F
    tri = F[:, 3] < 0
    out: dict = {"faces": int(len(F)), "quads": float(np.mean(~tri)), "vertices": int(len(V))}
    polys = qm.polys()
    E = _neighbours(polys, len(V))
    deg = np.bincount(E.ravel(), minlength=len(V))
    out["valence4"] = float(np.mean(deg == 4))
    # corner angles of quads
    Qd = F[~tri]
    ang = []
    for k in range(4):
        a = V[Qd[:, (k - 1) % 4]] - V[Qd[:, k]]
        b = V[Qd[:, (k + 1) % 4]] - V[Qd[:, k]]
        ang.append(np.degrees(np.arccos(np.clip(_dot(_unit(a), _unit(b)), -1, 1))))
    ang = np.stack(ang, 1) if len(Qd) else np.zeros((0, 4))
    out["angles_ok"] = float(np.mean((ang >= 60) & (ang <= 120))) if len(ang) else 1.0
    # flipped (facing against the field's gradient) and degenerate (a corner under 5 degrees or no area)
    c = np.stack([V[np.where(F[:, k] >= 0, F[:, k], F[:, 0])] for k in range(4)], 1)
    ctr = np.where(tri[:, None], c[:, :3].mean(1), c.mean(1))
    fnrm = np.where(
        tri[:, None], np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), np.cross(c[:, 2] - c[:, 0], c[:, 3] - c[:, 1])
    )
    g = np.asarray(fn.gradient(ctr), np.float64) if fn is not None else qm.N[F[:, 0]]
    out["flipped"] = int(np.sum(_dot(fnrm, g) <= 0))
    small = np.zeros(len(F), bool)
    if len(Qd):
        small[~tri] = ang.min(1) < 5
    for k in range(3):
        a = c[:, (k + 1) % 3] - c[:, k]
        b = c[:, (k + 2) % 3] - c[:, k]
        at = np.degrees(np.arccos(np.clip(_dot(_unit(a), _unit(b)), -1, 1)))
        small |= tri & (at < 5)
    small |= np.linalg.norm(fnrm, axis=1) < 1e-6 * qm.edge**2
    out["degenerate"] = int(small.sum())
    # distance to the true surface: vertices and points inside each face
    lo, hi = V.min(0), V.max(0)
    size = float(np.max(hi - lo))
    u = (np.arange(samples) + 0.5) / samples
    uu, vv = np.meshgrid(u, u)
    uu, vv = uu.ravel(), vv.ravel()
    q = c[~tri]
    pts = [V]
    if len(q):
        pts.append(
            (
                (1 - uu)[None, :, None] * (1 - vv)[None, :, None] * q[:, None, 0]
                + uu[None, :, None] * (1 - vv)[None, :, None] * q[:, None, 1]
                + uu[None, :, None] * vv[None, :, None] * q[:, None, 2]
                + (1 - uu)[None, :, None] * vv[None, :, None] * q[:, None, 3]
            ).reshape(-1, 3)
        )
    if tri.any():
        pts.append(c[tri, :3].mean(1))
    pts = np.concatenate(pts)
    dist = np.abs(np.asarray(fn.distance(pts), np.float64)) if fn is not None else np.zeros(1)
    out["distance_p95"] = float(np.percentile(dist, 95) / size)
    out["distance_max"] = float(np.max(dist) / size)
    # sharp edges: the true creases (dense dual contouring edges whose faces meet at more than the angle),
    # sampled every tenth of an edge; a sample counts when a mesh edge running the same way passes within a tenth
    # of the target edge length
    if store is not None:
        d = dense(store, None, crease_angle, shapes=False)
        ce = d.E[d.crease]
    if store is not None and not len(ce):
        out["sharp_on_edges"], out["sharp_length"] = 1.0, 0.0
    elif store is not None:
        A, Bv = d.V[ce[:, 0]], d.V[ce[:, 1]]
        L = np.linalg.norm(Bv - A, axis=1)
        tt = (np.arange(4) + 0.5) / 4
        S = (A[:, None] + (Bv - A)[:, None] * tt[None, :, None]).reshape(-1, 3)
        Sw = np.repeat(L / 4, 4)
        Sd = np.repeat(_unit(Bv - A), 4, 0)
        from scipy.spatial import KDTree

        ea, eb = V[E[:, 0]], V[E[:, 1]]
        tree = KDTree(0.5 * (ea + eb))
        k = min(8, len(E))
        _, idx = tree.query(S, k)
        idx = idx.reshape(len(S), -1)
        a, b = ea[idx], eb[idx]
        ab = b - a
        t = np.clip(_dot(S[:, None] - a, ab) / np.maximum(_dot(ab, ab), 1e-30), 0, 1)
        dd = np.linalg.norm(a + ab * t[..., None] - S[:, None], axis=-1)
        par = np.abs(_dot(_unit(ab), Sd[:, None])) > 0.8
        hit = ((dd < 0.1 * qm.edge) & par).any(1)
        out["sharp_on_edges"] = float((Sw * hit).sum() / max(Sw.sum(), 1e-30)) if len(S) else 1.0
        out["sharp_length"] = float(L.sum())
    if qm.uv is not None:
        out.update(uv_stretch(qm))
    out["open_edges"] = open_edges(qm.polys())
    out["pass"] = {
        k: (out[k] <= v if k in ("distance_p95", "flipped", "degenerate", "open_edges") else out[k] >= v)
        for k, v in GATE.items()
        if k in out
    }
    return out


# -- UVs ------------------------------------------------------------------------------------------------------------
UV_STRETCH = 0.10  # a face is within the limit when its UV map stretches no direction by more than 10%


def _face_adjacency(F: np.ndarray, seam: set):
    """Pairs of faces sharing an edge that is not a seam."""
    ef: dict = {}
    for fi, f in enumerate(F):
        f = f[f >= 0]
        k = len(f)
        for a in range(k):
            ef.setdefault(_ekey(int(f[a]), int(f[(a + 1) % k])), []).append(fi)
    pairs = [(fs[0], fs[1]) for e, fs in ef.items() if len(fs) == 2 and e not in seam]
    return np.asarray(pairs, np.int64).reshape(-1, 2), ef


def _tris_of(F: np.ndarray, faces: np.ndarray):
    """Triangles (as vertex ids) of the given faces and, per triangle, the face it came from."""
    f = F[faces]
    q = f[:, 3] >= 0
    t = [f[:, [0, 1, 2]], f[q][:, [0, 2, 3]]]
    owner = [faces, faces[q]]
    return np.concatenate(t), np.concatenate(owner)


def _local2d(V: np.ndarray, T: np.ndarray):
    """Each triangle in its own plane: (x1, x2, y2) with corner 0 at the origin and corner 1 on the x axis."""
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    e1 = b - a
    x1 = np.linalg.norm(e1, axis=1)
    u = e1 / np.maximum(x1, 1e-30)[:, None]
    e2 = c - a
    x2 = _dot(e2, u)
    y2 = np.linalg.norm(e2 - u * x2[:, None], axis=1)
    return x1, x2, y2


def _lscm(V: np.ndarray, T: np.ndarray, nv: int) -> np.ndarray:
    """Least-squares conformal map of triangles T (local vertex ids < nv): (nv, 2)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import lsqr

    x1, x2, y2 = _local2d(V, T)
    area2 = np.maximum(x1 * y2, 1e-30)
    s = 1.0 / np.sqrt(area2)
    # per triangle: sum_k W_k u_k = 0 with complex W (Levy et al.): W0 = (x2 - x1) + i y2 ... standard form
    W = np.stack([(x2 - x1) + 1j * (0 - y2), (0 - x2) + 1j * (y2 - 0), x1 + 1j * 0], 1) * s[:, None]
    # complex row r: sum_k W_k (u_k + i v_k) -> real rows [Re, Im]
    m = len(T)
    rows_re, cols, vre, vim = [], [], [], []
    for k in range(3):
        rows_re.append(np.arange(m))
        cols.append(T[:, k])
        vre.append(W[:, k].real)
        vim.append(W[:, k].imag)
    r = np.concatenate(rows_re)
    c = np.concatenate(cols)
    wr, wi = np.concatenate(vre), np.concatenate(vim)
    # unknowns [u (nv), v (nv)]; Re = wr u - wi v ; Im = wi u + wr v
    A = coo_matrix(
        (
            np.concatenate([wr, -wi, wi, wr]),
            (np.concatenate([r, r, r + m, r + m]), np.concatenate([c, c + nv, c, c + nv])),
        ),
        shape=(2 * m, 2 * nv),
    ).tocsr()
    # pin two far-apart vertices
    P = V[:nv]
    a = int(np.argmax(np.linalg.norm(P - P.mean(0), axis=1)))
    b = int(np.argmax(np.linalg.norm(P - P[a], axis=1)))
    d = float(np.linalg.norm(P[b] - P[a]))
    pins = {a: (0.0, 0.0), b: (d, 0.0)}
    fixed = np.zeros(2 * nv, bool)
    val = np.zeros(2 * nv)
    for k, (u, v) in pins.items():
        fixed[k], fixed[k + nv] = True, True
        val[k], val[k + nv] = u, v
    rhs = -A[:, fixed] @ val[fixed]
    sol = lsqr(A[:, ~fixed], rhs, atol=1e-10, btol=1e-10, iter_lim=20 * nv)[0]
    out = val.copy()
    out[~fixed] = sol
    return np.stack([out[:nv], out[nv:]], 1)


def _arap(V: np.ndarray, T: np.ndarray, UV: np.ndarray, iters: int = 10) -> np.ndarray:
    """As-rigid-as-possible refinement of a flattening (local rotations, global cotangent solve)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import factorized

    nv = len(UV)
    x1, x2, y2 = _local2d(V, T)
    X = np.stack([np.zeros((len(T), 2)), np.stack([x1, np.zeros_like(x1)], 1), np.stack([x2, y2], 1)], 1)  # (m,3,2)
    # cotangent weights per half-edge (opposite corner k)
    cot = np.zeros((len(T), 3))
    for k in range(3):
        a, b = X[:, (k + 1) % 3] - X[:, k], X[:, (k + 2) % 3] - X[:, k]
        cr = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        cot[:, k] = np.clip(_dot(a, b) / np.maximum(np.abs(cr), 1e-30), -1e3, 1e3)
    cot = np.maximum(cot, 1e-3)  # keep the system positive for obtuse triangles
    I, J, Wt = [], [], []
    for k in range(3):
        i, j = T[:, (k + 1) % 3], T[:, (k + 2) % 3]
        w = 0.5 * cot[:, k]
        I += [i, j, i, j]
        J += [j, i, i, j]
        Wt += [-w, -w, w, w]
    L = coo_matrix((np.concatenate(Wt), (np.concatenate(I), np.concatenate(J))), shape=(nv, nv)).tocsc()
    L = L + coo_matrix(([1e-8], ([0], [0])), shape=(nv, nv)).tocsc()
    solve = factorized(L)
    U = UV.copy()
    for _ in range(iters):
        # local: best rotation per triangle
        S = np.zeros((len(T), 2, 2))
        for k in range(3):
            i, j = T[:, (k + 1) % 3], T[:, (k + 2) % 3]
            e = X[:, (k + 1) % 3] - X[:, (k + 2) % 3]
            u = U[i] - U[j]
            S += 0.5 * cot[:, k, None, None] * (u[:, :, None] * e[:, None, :])
        Uu, _, Vt = np.linalg.svd(S)
        R = Uu @ Vt
        flip = np.linalg.det(R) < 0
        if flip.any():
            Uu[flip, :, 1] *= -1
            R[flip] = Uu[flip] @ Vt[flip]
        b = np.zeros((nv, 2))
        for k in range(3):
            i, j = T[:, (k + 1) % 3], T[:, (k + 2) % 3]
            e = X[:, (k + 1) % 3] - X[:, (k + 2) % 3]
            r = 0.5 * cot[:, k, None] * np.einsum("mij,mj->mi", R, e)
            np.add.at(b, i, r)
            np.add.at(b, j, -r)
        U = np.stack([solve(b[:, 0]), solve(b[:, 1])], 1)
    return U


def _tri_stretch(V: np.ndarray, T: np.ndarray, U: np.ndarray):
    """Singular values (s1 >= s2) of each triangle's map from the surface to UV, and its surface area."""
    x1, x2, y2 = _local2d(V, T)
    a, b, c = U[T[:, 0]], U[T[:, 1]], U[T[:, 2]]
    # J maps local (x, y) to uv: columns from edges
    du1, du2 = b - a, c - a
    J = np.zeros((len(T), 2, 2))
    J[:, :, 0] = du1 / np.maximum(x1, 1e-30)[:, None]
    J[:, :, 1] = (du2 - J[:, :, 0] * x2[:, None]) / np.maximum(y2, 1e-30)[:, None]
    sv = np.linalg.svd(J, compute_uv=False)
    det = np.linalg.det(J)
    return sv[:, 0], sv[:, 1], 0.5 * x1 * y2, det


def _chart_uv(V: np.ndarray, F: np.ndarray, faces: np.ndarray):
    """Flatten one chart: (local vertex ids -> global, UV per local vertex, triangles in local ids, owner face
    per triangle, stretch-ok mask per triangle, triangle areas)."""
    T, own = _tris_of(F, faces)
    verts, Tl = np.unique(T, return_inverse=True)
    Tl = Tl.reshape(-1, 3)
    Vl = V[verts]
    U = _lscm(Vl, Tl, len(verts))
    if (_tri_stretch(Vl, Tl, U)[3] * _local2d(Vl, Tl)[0]).sum() < 0:  # the map came out mirrored
        U[:, 1] *= -1
    U = _arap(Vl, Tl, U)
    s1, s2, ar, det = _tri_stretch(Vl, Tl, U)
    k = float(np.sqrt((ar * s1 * s2).sum() / max(ar.sum(), 1e-30)))  # one scale for the chart: areas match
    U = U / max(k, 1e-30)
    s1, s2 = s1 / k, s2 / k
    ok = (np.maximum(s1, 1 / np.maximum(s2, 1e-30)) <= 1 + UV_STRETCH) & (det > 0)
    return verts, U, Tl, own, ok, ar


def _disk(F: np.ndarray, faces: np.ndarray) -> bool:
    """One boundary loop and Euler characteristic 1."""
    f = F[faces]
    ne = 0
    es: dict = {}
    vs = set()
    for x in f:
        x = x[x >= 0]
        vs.update(x.tolist())
        k = len(x)
        for a in range(k):
            e = _ekey(int(x[a]), int(x[(a + 1) % k]))
            es[e] = es.get(e, 0) + 1
    ne = len(es)
    chi = len(vs) - ne + len(f)
    if chi != 1:
        return False
    bnd = [e for e, c in es.items() if c == 1]
    if not bnd:
        return False
    E = np.asarray(bnd)
    on = np.unique(E)
    return len(np.unique(_components(int(on.max()) + 1, E)[on])) == 1


def _split_chart(V: np.ndarray, F: np.ndarray, faces: np.ndarray, adj: np.ndarray, normals: np.ndarray) -> list:
    """Two or more connected pieces: by the facing of the faces' normals when that splits it, else in half along
    the chart's longest direction."""
    sub = np.isin(adj[:, 0], faces) & np.isin(adj[:, 1], faces)
    a = adj[sub]
    lab = B.facing_of(normals[faces])
    pieces = _pieces(faces, a, lab)
    if len(pieces) > 1:
        return pieces
    c = V[F[faces][:, :3]].mean(1)
    d = c - c.mean(0)
    ax = np.linalg.svd(d, full_matrices=False)[2][0]
    t = d @ ax
    return _pieces(faces, a, (t > np.median(t)).astype(np.int64))


def _split_at_seams(faces: np.ndarray, adj: np.ndarray, pairs: np.ndarray, normals: np.ndarray) -> list:
    """A chart in two either side of the seams that end inside it (``pairs``: each seam's two faces): the seam
    faces seed the two sides by which way they lean (the first seam's normals), every other face joins the side
    that reaches it first over the chart's own edges."""
    lab = np.full(len(normals), -1, np.int64)
    ref = normals[pairs[0, 0]] - normals[pairs[0, 1]]
    lean = normals @ ref
    for f0, f1 in pairs:
        a, b = (f0, f1) if lean[f0] >= lean[f1] else (f1, f0)
        if lab[a] < 0:
            lab[a] = 0
        if lab[b] < 0:
            lab[b] = 1
    inside = np.zeros(len(normals), bool)
    inside[faces] = True
    a = adj[inside[adj[:, 0]] & inside[adj[:, 1]]]
    for _ in range(len(faces)):  # grow both sides one ring at a time
        grew = False
        for i, j in ((a[:, 0], a[:, 1]), (a[:, 1], a[:, 0])):
            m = (lab[i] >= 0) & (lab[j] < 0)
            if m.any():
                lab[j[m]] = lab[i[m]]
                grew = True
        if not grew:
            break
    return _pieces(faces, a, np.maximum(lab[faces], 0))


def _pieces(faces: np.ndarray, adj: np.ndarray, lab: np.ndarray) -> list:
    pos = {int(f): k for k, f in enumerate(faces)}
    li = np.array([pos[int(x)] for x in adj[:, 0]], np.int64) if len(adj) else np.zeros(0, np.int64)
    lj = np.array([pos[int(x)] for x in adj[:, 1]], np.int64) if len(adj) else np.zeros(0, np.int64)
    keep = lab[li] == lab[lj]
    comp = _components(len(faces), np.stack([li[keep], lj[keep]], 1))
    return [faces[comp == c] for c in np.unique(comp)]


def unwrap(qm: QuadMesh, max_charts: int = 4096, pad: float = 0.004, crease_angle: float = CREASE_ANGLE,
           extra_seams: set | None = None) -> None:
    """UVs per face corner (``qm.uv``) and the chart per face (``qm.chart``). Seams on the sharp edges and the
    boundaries between shapes; a chart that is not a disc, holds a seam that ends inside it, or stretches more than
    ``UV_STRETCH`` over more than 2% of its area is split (by facing, then in halves) and flattened again (least-squares conformal, then
    as-rigid-as-possible). Edges where the faces fold more than ``crease_angle`` are seams too (where a coarse
    mesh cuts across a crease instead of following it). Charts are packed into the unit square at one texel density.
    ``extra_seams``: more seam edges (``_ekey`` pairs), the user's seams marked on the field (unified.uv)."""
    V, F = qm.V, qm.F
    seam = {_ekey(int(a), int(b)) for a, b in qm.sharp} | set(extra_seams or ())
    normals = _face_normals(V, F)
    cos_c = np.cos(np.radians(crease_angle))
    _, ef = _face_adjacency(F, set())
    for e, fs in ef.items():
        if len(fs) != 2:
            continue
        if qm.shape is not None and qm.shape[fs[0]] != qm.shape[fs[1]]:
            seam.add(e)
        elif float(normals[fs[0]] @ normals[fs[1]]) < cos_c:
            seam.add(e)
    adj, _ = _face_adjacency(F, seam)
    comp = _components(len(F), adj)
    todo = [np.nonzero(comp == c)[0] for c in np.unique(comp)]
    # a seam that ends inside a chart (a crease path that stops short of a corner) cuts nothing: such a chart is
    # split too, where the split takes a seam's two faces apart (so no chart crosses a sharp edge)
    sp = np.array([fs for e, fs in ef.items() if len(fs) == 2 and e in seam], np.int64).reshape(-1, 2)
    mark = np.zeros(len(F), bool)

    def mark_pairs(pairs, faces) -> np.ndarray:
        mark[faces] = True
        both = mark[pairs[:, 0]] & mark[pairs[:, 1]]
        mark[faces] = False
        return both

    def inner(faces) -> int:
        return int(mark_pairs(sp, faces).sum())

    done = []
    while todo:
        faces = todo.pop()
        if len(faces) > 1 and len(done) + len(todo) < max_charts:
            if not _disk(F, faces):
                parts = _split_chart(V, F, faces, adj, normals)
                if len(parts) > 1:  # a split that makes no progress keeps the chart as it is
                    todo += parts
                    continue
            k = inner(faces) if len(sp) else 0
            if k:
                parts = _split_at_seams(faces, adj, sp[mark_pairs(sp, faces)], normals)
                if len(parts) > 1 and sum(inner(q) for q in parts) < k:
                    todo += parts
                    continue
            res = _chart_uv(V, F, faces)
            ok, ar = res[4], res[5]
            if (ar * ~ok).sum() > 0.02 * ar.sum() and len(faces) >= 8:
                parts = _split_chart(V, F, faces, adj, normals)
                if len(parts) > 1:
                    todo += parts
                    continue
            done.append((faces, res))
        else:
            done.append((faces, _chart_uv(V, F, faces)))
    # pack: each chart turned to its smallest box, shelves by height
    boxes = []
    for faces, (verts, U, Tl, own, ok, ar) in done:
        c = U - U.mean(0)
        if len(c) >= 2:
            ev = np.linalg.svd(c, full_matrices=False)[2]
            if np.linalg.det(ev) < 0:  # a turn, never a mirror
                ev[1] *= -1
            c = c @ ev.T
        lo = c.min(0)
        boxes.append((c - lo, c.max(0) - lo))
    total = sum(float(sz[0] * sz[1]) for _, sz in boxes)
    width = np.sqrt(total) * 1.15 + pad
    order = sorted(range(len(boxes)), key=lambda k: -boxes[k][1][1])
    x = y = shelf = 0.0
    offs = [None] * len(boxes)
    for k in order:
        w, h = boxes[k][1]
        if x + w > width and x > 0:
            x, y, shelf = 0.0, y + shelf + pad, 0.0
        offs[k] = np.array([x, y])
        x += w + pad
        shelf = max(shelf, h)
    side = max(width, y + shelf)
    uv = np.zeros((len(F), 4, 2))
    chart = np.zeros(len(F), np.int64)
    for k, (faces, (verts, U, Tl, own, ok, ar)) in enumerate(done):
        Uk = (boxes[k][0] + offs[k]) / side
        lookup = dict(zip(verts.tolist(), range(len(verts))))
        for fi in faces:
            f = F[fi]
            for a in range(4):
                if f[a] >= 0:
                    uv[fi, a] = Uk[lookup[int(f[a])]]
        chart[faces] = k
    qm.uv, qm.chart = uv, chart
    qm.stats["uv_charts"] = len(done)


def uv_stretch(qm: QuadMesh) -> dict:
    """Share of the surface area whose UV map stretches no direction by more than ``UV_STRETCH`` (each chart at
    its own best scale; the packing scales all charts alike), and the chart count."""
    if qm.uv is None:
        return {}
    okA = totA = 0.0
    for c in np.unique(qm.chart):
        faces = np.flatnonzero(qm.chart == c)
        T, own = _tris_of(qm.F, faces)
        # per-corner UVs of the triangles
        f = qm.F[faces]
        q = f[:, 3] >= 0
        uvt = np.concatenate([qm.uv[faces][:, [0, 1, 2]], qm.uv[faces][q][:, [0, 2, 3]]])
        x1, x2, y2 = _local2d(qm.V, T)
        a, b, cc = uvt[:, 0], uvt[:, 1], uvt[:, 2]
        J = np.zeros((len(T), 2, 2))
        J[:, :, 0] = (b - a) / np.maximum(x1, 1e-30)[:, None]
        J[:, :, 1] = ((cc - a) - J[:, :, 0] * x2[:, None]) / np.maximum(y2, 1e-30)[:, None]
        sv = np.linalg.svd(J, compute_uv=False)
        det = np.linalg.det(J)
        ar = 0.5 * x1 * y2
        k = float(np.sqrt((ar * sv[:, 0] * sv[:, 1]).sum() / max(ar.sum(), 1e-30)))
        s1, s2 = sv[:, 0] / k, sv[:, 1] / k
        ok = (np.maximum(s1, 1 / np.maximum(s2, 1e-30)) <= 1 + UV_STRETCH) & (det > 0)
        okA += float((ar * ok).sum())
        totA += float(ar.sum())
    return {"uv_stretch_ok": okA / max(totA, 1e-30), "uv_charts": int(len(np.unique(qm.chart)))}


# -- the gate set and the command line ------------------------------------------------------------------------------
def gate_parts() -> dict:
    """The F6 gate set as field models (sizes in metres, about 1 m long): a filleted hull with two bores, an L
    bracket with chamfered seams and a chamfered bolt hole, a pod hatch with two panel-line grooves and rounded
    edges, and a revolved knob (a lathe profile with three rims and a concave step)."""
    from ..fields.model import FieldModel

    def b(name, node, inputs=()):
        return FieldModel.build(name, node, list(inputs))

    def hull():
        body = b("hull", {"kind": "box", "size": [1.0, 0.6, 0.4], "round": 0.08})
        b1 = b(
            "bore",
            {
                "kind": "cylinder",
                "radius": 0.09,
                "height": 1.0,
                "round": 0.0,
                "transform": {"translate": [-0.25, 0, 0]},
            },
        )
        b2 = b(
            "bore2",
            {
                "kind": "cylinder",
                "radius": 0.06,
                "height": 1.0,
                "round": 0.0,
                "transform": {"translate": [0.25, 0.1, 0]},
            },
        )
        return b(
            "part",
            {"kind": "subtract", "children": ["hull", "bore", "bore2"], "blend": "round", "radius": 0.02},
            [body, b1, b2],
        )

    def bracket():
        base = b(
            "base", {"kind": "box", "size": [0.8, 0.5, 0.12], "round": 0.0, "transform": {"translate": [0, 0, -0.19]}}
        )
        up = b(
            "upright", {"kind": "box", "size": [0.12, 0.5, 0.5], "round": 0.0, "transform": {"translate": [-0.3, 0, 0]}}
        )
        el = b("l", {"kind": "union", "children": ["base", "upright"], "blend": "chamfer", "radius": 0.05}, [base, up])
        hole = b(
            "hole",
            {"kind": "cylinder", "radius": 0.06, "height": 1.0, "round": 0.0, "transform": {"translate": [0.15, 0, 0]}},
        )
        return b(
            "part", {"kind": "subtract", "children": ["l", "hole"], "blend": "chamfer", "radius": 0.02}, [el, hole]
        )

    def hatch():
        body = b("hatch", {"kind": "box", "size": [0.8, 0.8, 0.16], "round": 0.04})
        g1 = b("line1", {"kind": "box", "size": [0.01, 2, 2], "round": 0.0, "transform": {"translate": [0.15, 0, 0]}})
        g2 = b("line2", {"kind": "box", "size": [2, 0.01, 2], "round": 0.0, "transform": {"translate": [0, -0.2, 0]}})
        lines = b("lines", {"kind": "union", "children": ["line1", "line2"], "blend": "sharp"}, [g1, g2])
        return b(
            "part", {"kind": "groove", "children": ["hatch", "lines"], "depth": 0.02, "width": 0.012}, [body, lines]
        )

    def knob():
        half = [[0.35, -0.15], [0.35, -0.05], [0.25, 0.0], [0.2, 0.15]]
        pts = half + [[-x, z] for x, z in half[::-1]]  # mirrored across the axis, so the axis is inside
        return b("part", {"kind": "profile", "mode": "revolve", "points": pts})

    return {"hull": hull(), "bracket": bracket(), "hatch": hatch(), "knob": knob()}


def measure(part: str = "bracket", resolution: int = 400, faces: int = 5000, log=None) -> dict:
    """One gate part: its store at ``resolution`` cells along the longest side, the remesh and its quality."""
    try:
        import resource

        scale = 1 / 1024 if sys.platform != "darwin" else 1 / 1024**2  # ru_maxrss: KB on Linux, bytes on macOS
    except ImportError:  # Windows
        resource = None
    model = gate_parts()[part]
    lo, hi = model.bounds()
    t = time.perf_counter()
    st = B.BrickStore.from_field(model, float(np.max(hi - lo)) / resolution)
    t_store = time.perf_counter() - t
    t = time.perf_counter()
    qm = remesh(st, model, faces=faces)
    t_mesh = time.perf_counter() - t
    q = quality(qm, model, st)
    q.update(
        part=part,
        resolution=resolution,
        target_faces=faces,
        store_seconds=t_store,
        remesh_seconds=t_mesh,
        steps=qm.stats["seconds"],
        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale if resource else float("nan"),
    )
    if log:
        log(
            f"{part}: {q['faces']} faces, quads {q['quads']:.3f}, valence 4 {q['valence4']:.3f}, sharp "
            f"{q['sharp_on_edges']:.3f}, distance p95 {q['distance_p95']:.5f}, angles {q['angles_ok']:.3f}, "
            f"flipped {q['flipped']}, degenerate {q['degenerate']}, uv {q.get('uv_stretch_ok', 0):.3f}; "
            f"store {t_store:.1f} s + remesh {t_mesh:.1f} s, peak {q['peak_rss_mb']:.0f} MB"
        )
    return q


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m orrunfx.unified.quadmesh", description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--part",
        action="append",
        choices=("hull", "bracket", "hatch", "knob"),
        help="gate part (repeat; default all four, each in its own process for its peak memory)",
    )
    ap.add_argument("--resolution", type=int, default=400)
    ap.add_argument("--faces", type=int, default=5000)
    ap.add_argument("--out", type=Path, help="write the JSON here")
    a = ap.parse_args(argv)
    parts = a.part or ["hull", "bracket", "hatch", "knob"]
    if len(parts) == 1:
        res = [measure(parts[0], a.resolution, a.faces, log=lambda s: print(s, file=sys.stderr))]
    else:
        import subprocess
        import tempfile

        res = []
        with tempfile.TemporaryDirectory() as tmp:
            for p in parts:
                f = Path(tmp) / f"{p}.json"
                out = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "orrunfx.unified.quadmesh",
                        "--part",
                        p,
                        "--resolution",
                        str(a.resolution),
                        "--faces",
                        str(a.faces),
                        "--out",
                        str(f),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                lines = [x for x in out.stderr.splitlines() if x.startswith(p + ":")]
                sys.stderr.write("".join(x + "\n" for x in lines))
                res += json.loads(f.read_text())["parts"]
    doc = {
        "machine": {"cpus": __import__("os").cpu_count(), "platform": __import__("platform").platform()},
        "gate": GATE,
        "parts": res,
        "pass": all(all(r["pass"].values()) for r in res),
    }
    text = json.dumps(doc, indent=1, default=float)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
