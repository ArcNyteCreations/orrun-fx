# SPDX-License-Identifier: GPL-3.0-or-later
"""U2: views from bricks (docs/UNIFIED_FIELD.md "U2: views from bricks").

The brick store (``bricks.BrickStore``) is the object; splats, quads, particles and strands are throwaway views
made from it on demand, at any level of detail, for a whole store or one region of it:

* ``surface(store, level)``: one point per surface cell (a cell whose 8 corners change sign), placed by dual
  contouring on the store's own corners (the distance is linear along a cell edge, so the crossings are exact for
  what the store holds) and, in level-0 sharp-edge cells, on the stored planes, so edges and corners stay sharp.
  Normals are the store's gradient by central differences at the cell corners, interpolated to the point (the
  renderer's FR0 found these 4x better than the trilinear gradient).
* ``quads(store, level)``: the dual contouring mesh of those points, one quad per crossing cell edge, wound
  outwards; the same mesh ``fields.mesh.mesh_field`` makes from a field model, read from bricks instead.
* ``splats(store, level)``: one surfel per surface cell, sized to the surface area the cell holds
  (``cell^2 / |n|_1`` for a plane), coloured from the store's ``colour`` tiles, packed as a ``SplatStore``. No
  mesh in between: this is the view U0 timed against "field to quads, triangles, SplatStore".
* ``particles(store, spacing)``: points filling the inside on a jittered grid; whole top-level cells that are
  inside are filled without reading the distance, only cells near the surface are tested.
* ``strands(store, count, length)``: fibres grown from roots spread over the surface by area (or by a custom
  channel as density), along the normal with an optional droop.

**Posing is a deform view.** The store holds the rest pose (agreed with the renderer and the modelling track);
``Skin`` (linear blend skinning from bone matrices and per-point weights, the weights read from the store's
custom channels when wanted), ``Shell`` (a posed tetrahedral skin shell) and ``Affine`` move a view's points, normals and splat frames after it is made.
Static objects never pay for it. Instances are the same step: ``splats``/``quads``/... of an assembly make each
referenced store's view once and place it by every instance transform.

Edit layers are applied first (``BrickStore.resolve``); a view never reads half-applied layers. Each element
carries the Morton key of the brick that made it (``brick``), so a caller can remake one region after an edit
(``region=(lo, hi)``) and splice it in. Nothing in the app reads these yet except the ``Field Views`` node.
``python -m orrunfx.unified.views`` measures them against U0's chain (``--help``).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import bricks as B

BRICK = B.BRICK
PAD = 11  # corners -1 .. 9 of a brick: its own 8 cells' corners plus one ring for central differences
_C8 = np.array([(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)], np.int64)  # cell corner j = x+2y+4z
_E12 = np.array([(0, 1), (2, 3), (4, 5), (6, 7),  # along x
                 (0, 2), (1, 3), (4, 6), (5, 7),  # along y
                 (0, 4), (1, 5), (2, 6), (3, 7)], np.int64)  # along z
_N27 = np.array([(x, y, z) for z in (-1, 0, 1) for y in (-1, 0, 1) for x in (-1, 0, 1)], np.int64)
# per neighbour offset -1 / 0 / +1 along an axis: its source cells and where they go in the padded grid
_SRC = {-1: slice(7, 8), 0: slice(0, 8), 1: slice(0, 2)}
_DST = {-1: slice(0, 1), 0: slice(1, 9), 1: slice(9, 11)}
KEY_BITS = 21


def cell_key(c: np.ndarray) -> np.ndarray:
    """A sortable int64 key per global cell (m, 3) (cells are >= -1: the grid has headroom below the object)."""
    c = np.asarray(c, np.int64) + 1
    return c[:, 0] | (c[:, 1] << KEY_BITS) | (c[:, 2] << (2 * KEY_BITS))


# -- the padded corner grid of a set of bricks ------------------------------------------------------------------------
def corner_grid(store: B.BrickStore, lv: int, idx: np.ndarray):
    """Distances at corners -1 .. 9 of level ``lv`` bricks ``idx``: ``(G, real)``, (k, 11, 11, 11) float32
    [z, y, x] and whether each value is the store's. A brick's own corners and its stored neighbours' are real.
    A neighbour that is not stored holds no surface (any cell the surface crosses keeps its brick), so it has one
    sign throughout: one read of the coarser level at its centre gives it, and its corners get that sign at the
    band's edge (not real: gradients there are taken one-sided). The dense top level reads past its edge as
    ``BrickStore`` does (clamped)."""
    L = store.levels[lv]
    k = len(idx)
    coord = L.coord[idx].astype(np.int64)
    sdf = np.asarray(L.sdf).reshape(-1, BRICK, BRICK, BRICK)
    q = np.zeros((k, PAD, PAD, PAD), np.uint8)
    real = np.zeros((k, PAD, PAD, PAD), bool)
    nc = (coord[:, None, :] + _N27[None]).reshape(-1, 3)
    nb = L.find(nc).reshape(k, 27)
    top = lv == len(store.levels) - 1
    if not top and (nb < 0).any():
        mi = np.nonzero(nb.reshape(-1) < 0)[0]
        side = BRICK * store.cell_at(lv)
        sgn = store._sdf_level(store.origin + (nc[mi] + 0.5) * side, lv + 1, store.far()) < 0
        fill = np.full(k * 27, 255, np.uint8)
        fill[mi[sgn]] = 0
        fill = fill.reshape(k, 27)
    for j, (ox, oy, oz) in enumerate(_N27.tolist()):
        dz, dy, dx = _DST[oz], _DST[oy], _DST[ox]
        has = np.nonzero(nb[:, j] >= 0)[0]
        if len(has):
            q[has, dz, dy, dx] = sdf[nb[has, j]][:, _SRC[oz], _SRC[oy], _SRC[ox]]
            real[has, dz, dy, dx] = True
        if not top:
            no = np.nonzero(nb[:, j] < 0)[0]
            if len(no):
                q[no, dz, dy, dx] = fill[no, j][:, None, None, None]
    G = store.dequantise(q, lv)
    if top:
        miss = np.argwhere(~real)
        if len(miss):
            c = coord[miss[:, 0]] * BRICK + miss[:, [3, 2, 1]] - 1
            G[~real] = store._corner_values(c, lv, store.far())
            real[:] = True
    return G, real


# -- surface points (dual contouring on the bricks' corners) ---------------------------------------------------------
@dataclass
class Surface:
    """One point per surface cell of one level."""

    level: int
    cell: float
    P: np.ndarray  # (m, 3) float64 world points
    N: np.ndarray  # (m, 3) float32 unit outward normals
    key: np.ndarray  # (m,) int64 global cell keys (``cell_key``), sorted
    brick: np.ndarray  # (m,) int64 Morton key of the brick holding the cell
    sharp: np.ndarray  # (m,) bool: placed on stored sharp-edge planes

    def __len__(self) -> int:
        return len(self.P)


def _qef(A: np.ndarray, rhs: np.ndarray, mass: np.ndarray, nb: np.ndarray, svd_tol: float) -> np.ndarray:
    """The point that best fits the tangent planes (A = sum n n^T, rhs = sum n (n . x)), biased to the mass point
    by a truncated solve; nearly flat cells move the mass point along their mean normal only (as the mesher)."""
    r = rhs - np.einsum("nij,nj->ni", A, mass)
    qa = np.einsum("ni,nij,nj->n", nb, A, nb)
    flat = np.trace(A, axis1=1, axis2=2) - qa <= 0.25 * svd_tol * qa
    V = mass + nb * (np.einsum("ni,ni->n", nb, r) / np.maximum(qa, 1e-30))[:, None]
    hard = np.nonzero(~flat)[0]
    if len(hard):
        S, W = np.linalg.eigh(A[hard])
        Sinv = np.where(S > svd_tol * S[:, -1:], 1.0 / np.maximum(S, 1e-30), 0.0)
        V[hard] = mass[hard] + np.einsum("nij,nj,nkj,nk->ni", W, Sinv, W, r[hard])
    return V


def _cells(store: B.BrickStore, lv: int, idx: np.ndarray, svd_tol: float = 0.1, edges: bool = False):
    """Surface cells of level ``lv`` bricks ``idx``: (P, N, global cell coords, brick index, sharp), and with
    ``edges`` the quads of the crossing edges these bricks own (``_edge_quads``)."""
    L = store.levels[lv]
    cl = store.cell_at(lv)
    G, real = corner_grid(store, lv, idx)
    ins = G < 0
    own = ins[:, 1:10, 1:10, 1:10]  # corners 0..8
    cnt = np.zeros((len(idx), BRICK, BRICK, BRICK), np.int8)
    for x, y, z in _C8:
        cnt += own[:, z:z + BRICK, y:y + BRICK, x:x + BRICK]
    sc = np.argwhere((cnt > 0) & (cnt < 8))  # (m, 4): brick-in-chunk, z, y, x
    m = len(sc)
    eq = _edge_quads(L, idx, own) if edges else None
    if not m:
        z3 = np.zeros((0, 3))
        return z3, z3.astype(np.float32), np.zeros((0, 3), np.int64), np.zeros(0, np.int64), np.zeros(0, bool), eq
    b, loc = sc[:, 0], sc[:, [3, 2, 1]]  # loc in x, y, z
    flat = G.reshape(len(idx), -1)
    s = np.array([PAD * PAD, PAD, 1], np.int64)  # strides of z, y, x in the padded grid
    base = b * PAD**3 + ((loc[:, ::-1] + 1) * s).sum(1)  # corner (0,0,0) of each cell
    co = (_C8[:, ::-1] * s).sum(1)  # corner offsets
    ci = base[:, None] + co[None]  # (m, 8)
    Gf = flat.reshape(-1)
    D = Gf[ci]  # (m, 8)
    Rf = real.reshape(-1)
    gs = []
    for a in range(3):  # central differences, one-sided next to a neighbour the store doesn't hold
        up, dn = ci + s[2 - a], ci - s[2 - a]
        ru, rd = Rf[up], Rf[dn]
        gu, gd = Gf[up], Gf[dn]
        gs.append(np.where(ru & rd, 0.5 * (gu - gd), np.where(ru, gu - D, D - gd)))
    g = np.stack(gs, -1) * np.float32(1 / cl)  # (m, 8, 3)
    # crossings on the 12 edges: linear along an edge, exact for the trilinear distance the store holds
    d0, d1 = D[:, _E12[:, 0]], D[:, _E12[:, 1]]
    cross = (d0 < 0) != (d1 < 0)
    t = np.where(cross, d0 / np.where(cross, d0 - d1, 1), 0.0).astype(np.float32)
    c0 = _C8[_E12[:, 0]].astype(np.float32)
    c1 = _C8[_E12[:, 1]].astype(np.float32)
    X = c0[None] + t[..., None] * (c1 - c0)[None]  # (m, 12, 3) in cell units, from the cell's min corner
    Ng = g[:, _E12[:, 0]] + t[..., None] * (g[:, _E12[:, 1]] - g[:, _E12[:, 0]])
    Ng /= np.maximum(np.linalg.norm(Ng, axis=-1, keepdims=True), 1e-20)
    w = cross.astype(np.float32)
    cntc = np.maximum(w.sum(1), 1)
    mass = (X * w[..., None]).sum(1) / cntc[:, None]
    Nw = Ng * w[..., None]
    A = np.einsum("nei,nej->nij", Nw, Ng).astype(np.float64)
    rhs = np.einsum("nei,ne->ni", Nw, np.einsum("nei,nei->ne", Ng, X)).astype(np.float64)
    nb = Nw.sum(1)
    nb /= np.maximum(np.linalg.norm(nb, axis=1, keepdims=True), 1e-20)
    V = _qef(A, rhs, mass.astype(np.float64), nb.astype(np.float64), svd_tol)
    sharp = np.zeros(m, bool)
    if lv == 0 and len(L.edge_cell):  # stored sharp-edge planes: the vertex goes where they meet
        cid = idx[b].astype(np.int64) * 512 + loc[:, 2] * 64 + loc[:, 1] * 8 + loc[:, 0]
        j = np.minimum(np.searchsorted(L.edge_cell, cid), len(L.edge_cell) - 1)
        e = np.nonzero(np.asarray(L.edge_cell)[j] == cid)[0]
        e = e[B.crease_through(np.asarray(L.edge_planes)[j[e]])]  # a crease in the cell, not a face beside one
        if len(e):
            pl = np.asarray(L.edge_planes)[j[e]]
            cnt_p = (pl[:, 0] & 3).astype(np.int64)
            Ae = np.zeros((len(e), 3, 3))
            re = np.zeros((len(e), 3))
            for kk in range(B.EDGE_PLANES):
                n = B.oct_decode(pl[:, 1 + 3 * kk:3 + 3 * kk]).astype(np.float64)
                o = (pl[:, 3 + 3 * kk].astype(np.float64) - 128) / 127 * B.EDGE_RANGE  # cells, from the centre
                use = (cnt_p > kk)[:, None]
                n = n * use
                Ae += n[:, :, None] * n[:, None, :]
                re += n * (o + 0.5 * n.sum(1))[:, None]  # plane n . x = o, x from the min corner in cells
            nbe = nb[e].astype(np.float64)
            V[e] = _qef(Ae, re, mass[e].astype(np.float64), nbe, svd_tol)
            sharp[e] = True
    V = np.clip(V, -0.5, 1.5)
    # normal: the corner gradients, trilinear at the point
    f = np.clip(V, 0, 1).astype(np.float32)
    wx = np.stack([1 - f[:, 0], f[:, 0]], 1)
    wy = np.stack([1 - f[:, 1], f[:, 1]], 1)
    wz = np.stack([1 - f[:, 2], f[:, 2]], 1)
    w8 = wx[:, _C8[:, 0]] * wy[:, _C8[:, 1]] * wz[:, _C8[:, 2]]
    N = np.einsum("nk,nki->ni", w8, g)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)
    gc = L.coord[idx[b]].astype(np.int64) * BRICK + loc
    P = store.origin + (gc + V) * cl
    return P, N.astype(np.float32), gc, idx[b].astype(np.int64), sharp, eq


def _resolved(store: B.BrickStore) -> B.BrickStore:
    return store.resolve() if any(ly.enabled for ly in store.layers) else store


def _region_bricks(store: B.BrickStore, lv: int, region, ring: int = 0) -> np.ndarray:
    L = store.levels[lv]
    if region is None:
        return np.arange(len(L))
    side = BRICK * store.cell_at(lv)
    lo = np.floor((np.asarray(region[0], np.float64) - store.origin) / side).astype(np.int64) - ring
    hi = np.floor((np.asarray(region[1], np.float64) - store.origin) / side).astype(np.int64) + ring
    c = L.coord.astype(np.int64)
    return np.nonzero(((c >= lo) & (c <= hi)).all(1))[0]


def surface(store: B.BrickStore, level: int = 0, region=None, chunk: int = 1024, svd_tol: float = 0.1,
            workers: int | None = None, _ring: int = 0, _edges: bool = False):
    """One point and normal per surface cell of ``level`` (all bricks, or those overlapping the world box
    ``region``). The store's own bricks only; edit layers must be resolved (``views`` callers do it). Chunks of
    ``chunk`` bricks run on ``workers`` threads (default: the CPUs; numpy releases the GIL in its loops)."""
    lv = min(level, len(store.levels) - 1)
    idx = _region_bricks(store, lv, region, _ring)
    inner = _region_bricks(store, lv, region) if _ring else idx
    own = np.isin(idx, inner) if _ring else None
    parts = [idx[s:s + chunk] for s in range(0, len(idx), chunk)]

    def run(k):
        part = parts[k]
        if not _edges:
            return _cells(store, lv, part, svd_tol)
        res = _cells(store, lv, part, svd_tol, edges=True)
        if own is not None:  # a region's ring of bricks gives vertices, not quads
            q, o = res[5]
            mine = np.isin(o, store.levels[lv].key[part[own[k * chunk:k * chunk + len(part)]]])
            res = (*res[:5], (q[mine], o[mine]))
        return res

    res = _map(run, list(range(len(parts))), workers)
    lst = list(zip(*res, strict=True)) if res else [[]] * 6
    Ps, Ns, Cs, Bs, Ss, Es = lst
    if not Ps:
        z = np.zeros((0, 3))
        surf = Surface(lv, store.cell_at(lv), z, z.astype(np.float32), np.zeros(0, np.int64), np.zeros(0, np.int64),
                       np.zeros(0, bool))
        return (surf, Es) if _edges else surf
    P, N, gc = np.concatenate(Ps), np.concatenate(Ns), np.concatenate(Cs)
    key = cell_key(gc)
    order = np.argsort(key, kind="stable")
    bi = np.concatenate(Bs)[order]
    surf = Surface(lv, store.cell_at(lv), P[order], N[order], key[order], store.levels[lv].key[bi].astype(np.int64),
                   np.concatenate(Ss)[order])
    return (surf, Es) if _edges else surf


def _map(fn, items: list, workers: int | None = None) -> list:
    workers = min(os.cpu_count() or 1, 8) if workers is None else max(1, int(workers))
    if workers == 1 or len(items) < 2:
        return [fn(x) for x in items]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))


# -- quads ---------------------------------------------------------------------------------------------------------
@dataclass
class Mesh:
    V: np.ndarray  # (n, 3) float64
    Q: np.ndarray  # (m, 4) int64, wound outwards
    N: np.ndarray  # (n, 3) float32
    cell: float
    brick: np.ndarray  # (m,) Morton key of the brick that owns each quad's edge
    instance: np.ndarray | None = None  # (m,) int64: the assembly's instance a quad came from, -1 the store's own

    def triangles(self) -> np.ndarray:
        from ..fields.mesh import split_quads

        return split_quads(self.Q, self.V, normals=self.N)


def _edge_quads(L: B.Level, idx: np.ndarray, ins: np.ndarray):
    """Quads, as 4 global cell keys wound outwards, for the crossing edges owned by bricks ``idx`` (an edge
    belongs to the brick of its lower corner, so each is found once). ``ins``: (k, 9, 9, 9) inside at corners
    0..8 [z, y, x]. Returns (keys (e, 4), owner brick Morton keys (e,))."""
    out, owner = [], []
    for axis in range(3):
        a = [slice(0, BRICK)] * 3
        b = [slice(0, BRICK)] * 3
        b[2 - axis] = slice(1, BRICK + 1)
        lower = ins[(slice(None), *a)]
        e = np.argwhere(lower != ins[(slice(None), *b)])
        if not len(e):
            continue
        bk, o = e[:, 0], e[:, [3, 2, 1]]
        lower_inside = lower[bk, e[:, 1], e[:, 2], e[:, 3]]
        gc = L.coord[idx[bk]].astype(np.int64) * BRICK + o
        o1, o2 = [k for k in range(3) if k != axis]
        cs = []
        for d1, d2 in ((0, 0), (-1, 0), (-1, -1), (0, -1)):  # counter-clockwise in (o1, o2), as the mesher
            cc = gc.copy()
            cc[:, o1] += d1
            cc[:, o2] += d2
            cs.append(cell_key(cc))
        ck = np.stack(cs, 1)
        flip = lower_inside ^ (axis == 1)  # outward is +axis when the lower end is inside (-axis for y)
        out.append(np.where(flip[:, None], ck, ck[:, ::-1]))
        owner.append(L.key[idx[bk]].astype(np.int64))
    if not out:
        return np.zeros((0, 4), np.int64), np.zeros(0, np.int64)
    return np.concatenate(out), np.concatenate(owner)


def quads(store: B.BrickStore, level: int = 0, region=None, chunk: int = 1024) -> Mesh:
    """The dual contouring mesh of the store at ``level`` (or of the world box ``region``): one vertex per
    surface cell, one quad per crossing cell edge. Instances are placed (``Affine``) and appended."""
    st = _resolved(store)
    parts = []
    if st.levels:
        lv = min(level, len(st.levels) - 1)
        surf, es = surface(st, lv, region, chunk, _ring=1 if region is not None else 0, _edges=True)
        ck = np.concatenate([e[0] for e in es]) if es else np.zeros((0, 4), np.int64)
        O = np.concatenate([e[1] for e in es]) if es else np.zeros(0, np.int64)
        vi = np.minimum(np.searchsorted(surf.key, ck), max(len(surf.key) - 1, 0))
        ok = (surf.key[vi] == ck).all(1) if len(surf.key) else np.zeros(len(ck), bool)
        Q, O = vi[ok], O[ok]
        if region is None:
            parts.append(Mesh(surf.P, Q, surf.N, surf.cell, O))
        else:  # drop the ring's vertices no quad uses
            used = np.unique(Q)
            remap = np.full(len(surf), -1, np.int64)
            remap[used] = np.arange(len(used))
            parts.append(Mesh(surf.P[used], remap[Q], surf.N[used], surf.cell, O))
    for ref, xf, ids in _instances(st):
        m = None if region is not None else quads(ref, level)
        for x, i in zip(xf, ids, strict=True):
            mi = m if m is not None else quads(ref, level, _local_region(region, x))
            mm = Affine(x).mesh(mi)
            mm.instance = np.full(len(mm.Q), i, np.int64)
            parts.append(mm)
    out = _join_meshes(parts, st.cell)
    if out.instance is not None and len(out.Q):
        keep = _hero_keep(st, out.V[out.Q].mean(1), out.instance)
        if not keep.all():
            used = np.unique(out.Q[keep])
            remap = np.full(len(out.V), -1, np.int64)
            remap[used] = np.arange(len(used))
            out = Mesh(out.V[used], remap[out.Q[keep]], out.N[used], out.cell, out.brick[keep], out.instance[keep])
    return out


def _hero_keep(st: B.BrickStore, P: np.ndarray, inst: np.ndarray) -> np.ndarray:
    """Which elements (world points ``P``, from instance ``inst``, -1 the store's own) a view keeps where hero
    instances (bricks format 2) cover: each point belongs to the highest-priority hero whose weight there is 1/2 or
    more, else to the plain surfaces, so the body and a hero store never both show (the seam is where the read's
    blend is half way)."""
    st._pad_instances()
    if not (st.inst_priority > 0).any():
        return np.ones(len(P), bool)
    owner = np.full(len(P), -1, np.int64)
    for sel, i, w, _lp in st._hero_weights(np.asarray(P, np.float64)):  # lowest priority first: last wins
        owner[sel[w >= 0.5]] = i
    hero = (inst >= 0) & (st.inst_priority[np.maximum(inst, 0)] > 0)
    return np.where(hero, owner == inst, owner == -1)


def _join_meshes(parts: list[Mesh], cell: float) -> Mesh:
    if not parts:
        return Mesh(np.zeros((0, 3)), np.zeros((0, 4), np.int64), np.zeros((0, 3), np.float32), cell,
                    np.zeros(0, np.int64))
    if len(parts) == 1:
        return parts[0]
    off = np.cumsum([0] + [len(p.V) for p in parts[:-1]])
    inst = None
    if any(p.instance is not None for p in parts):
        inst = np.concatenate([np.full(len(p.Q), -1, np.int64) if p.instance is None else p.instance for p in parts])
    return Mesh(np.concatenate([p.V for p in parts]), np.concatenate([p.Q + o for p, o in zip(parts, off, strict=True)]),
                np.concatenate([p.N for p in parts]), parts[0].cell, np.concatenate([p.brick for p in parts]), inst)


def _instances(st: B.BrickStore):
    for ri, ref in enumerate(st.refs):
        sel = np.nonzero(st.inst_ref == ri)[0]
        if len(sel):
            yield ref, st.inst_xf[sel].astype(np.float64), sel.astype(np.int64)


def _local_region(region, xf: np.ndarray):
    """A world box as the box around it in an instance's own frame (``xf`` local to world, 3x4)."""
    lo, hi = (np.asarray(b, np.float64) for b in region)
    c = np.array([[(hi if (k >> a) & 1 else lo)[a] for a in range(3)] for k in range(8)])
    loc = (c - xf[:, 3]) @ np.linalg.inv(xf[:, :3]).T
    return loc.min(0), loc.max(0)


# -- splats --------------------------------------------------------------------------------------------------------
@dataclass
class Splats:
    """Surfels: centre, unit normal (the splat's local z), radius (one sigma), colour, brick key."""

    P: np.ndarray  # (n, 3) float64
    N: np.ndarray  # (n, 3) float32
    radius: np.ndarray  # (n,) float32
    colour: np.ndarray  # (n, 3) float32 linear 0..1
    brick: np.ndarray  # (n,) int64 (the referenced store's brick for an instance's splats)
    opacity: np.ndarray | None = None
    instance: np.ndarray | None = None  # (n,) int64: the assembly's instance, -1 the store's own (None: all own)

    def __len__(self) -> int:
        return len(self.P)

    def area(self) -> float:
        return float(np.pi * np.square(self.radius.astype(np.float64)).sum())

    def store(self, positions: str = "f32"):
        """Pack as the compact ``core.splatstore.SplatStore`` the viewport and the stream take."""
        from ..core.splatstore import from_surfels

        op = np.ones(len(self.P), np.float32) if self.opacity is None else self.opacity
        return from_surfels(self.P, self.N, self.radius, self.colour, op, positions=positions)


def _colour(st: B.BrickStore, P: np.ndarray, N: np.ndarray, lv: int, channel: str = "colour") -> np.ndarray:
    if channel not in st.tile_channels and channel not in st.voxel_channels:
        return np.full((len(P), 3), 0.5, np.float32)
    v = st._own_sample(channel, P, N, lv)[:, :3]
    if v.shape[1] == 1:
        v = np.repeat(v, 3, 1)
    tile = st.tile_channels.get(channel)
    if tile is not None:  # tiles hold 0..255 like their textures; colour tiles are sRGB, FR2 shades linear
        v = np.clip(v / np.float32(255), 0, 1)
        if tile.encoding == "srgb":
            v = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    return np.ascontiguousarray(v, np.float32)


def splats(store: B.BrickStore, level: int = 0, region=None, colour: str | None = "colour", chunk: int = 1024,
           size: float = 1.0) -> Splats:
    """One round surfel per surface cell at ``level``: at the cell's dual-contouring point, facing its normal,
    with the radius (one sigma) of a disc of the surface area the cell holds (``cell^2 / |n|_1``, times ``size``),
    coloured from the tile channel ``colour`` (linear; None: grey). Instances placed and appended."""
    st = _resolved(store)
    parts = []
    if st.levels:
        lv = min(level, len(st.levels) - 1)
        s = surface(st, lv, region, chunk)
        area = (s.cell * s.cell) / np.abs(s.N).sum(1)
        r = (np.sqrt(area / np.pi) * size).astype(np.float32)
        col = _colour(st, s.P, s.N, lv, colour) if colour else np.full((len(s), 3), 0.5, np.float32)
        parts.append(Splats(s.P, s.N, r, col, s.brick))
    for ref, xf, ids in _instances(st):
        sp = None if region is not None else splats(ref, level, None, colour, chunk, size)
        for x, i in zip(xf, ids, strict=True):
            si = sp if sp is not None else splats(ref, level, _local_region(region, x), colour, chunk, size)
            si = Affine(x).splats(si)
            si.instance = np.full(len(si), i, np.int64)
            parts.append(si)
    if not parts:
        z = np.zeros((0, 3))
        return Splats(z, z.astype(np.float32), np.zeros(0, np.float32), z.astype(np.float32), np.zeros(0, np.int64))
    if len(parts) == 1:
        return parts[0]
    out = Splats(*(np.concatenate([getattr(p, k) for p in parts]) for k in ("P", "N", "radius", "colour", "brick")))
    if any(p.instance is not None for p in parts):
        out.instance = np.concatenate([np.full(len(p), -1, np.int64) if p.instance is None else p.instance
                                       for p in parts])
        keep = _hero_keep(st, out.P, out.instance)
        if not keep.all():
            inst = out.instance[keep]
            out = Splats(*(getattr(out, k)[keep] for k in ("P", "N", "radius", "colour", "brick")))
            out.instance = inst
    return out


# -- particles -----------------------------------------------------------------------------------------------------
@dataclass
class Particles:
    P: np.ndarray  # (n, 3) float64
    pscale: np.ndarray  # (n,) float32
    id: np.ndarray  # (n,) int64

    def __len__(self) -> int:
        return len(self.P)

    def geometry(self):
        """As a ``Geometry`` points wire (P, pscale, id), the form particle sims hand on."""
        from ..core.geometry import Geometry

        g = Geometry.from_points(self.P)
        g.set_attrib("point", "pscale", self.pscale.astype(np.float64)[:, None])
        g.set_attrib("point", "id", self.id[:, None], type="int")
        return g


def particles(store: B.BrickStore, spacing: float | None = None, count: int | None = None, seed: int = 0,
              jitter: float = 1.0, batch: int = 2_000_000) -> Particles:
    """Points filling the inside, about one per ``spacing`` cube (or about ``count`` of them), stratified: one
    jittered point per cube of a grid fine enough for ``spacing``, thinned at random to the density asked for.
    Cells are classified from the top level down (a cell whose centre is deeper than its half diagonal plus a
    cell is wholly in or out), so whole inside cells are filled without reading the distance; only points in
    cells at the surface, at the level whose cell is about ``spacing``, read the finest level."""
    st = _resolved(store)
    if not st.levels:
        raise ValueError("particles from an assembly: make them from each referenced store and place them")
    rng = np.random.default_rng(seed)
    top = len(st.levels) - 1
    ct = st.cell_at(top)
    if st.dense_top:
        lo_c = np.asarray(st.top0, np.int64) * BRICK
        n_top = np.asarray(st.top, np.int64) * BRICK
        cells = np.stack(np.meshgrid(*[np.arange(k) for k in n_top], indexing="ij"), -1).reshape(-1, 3) + lo_c
    else:  # a sparse store: the cells of its top level's bricks
        cells = (st.levels[top].coord.astype(np.int64)[:, None, :] * BRICK
                 + np.stack(np.meshgrid(*[np.arange(BRICK)] * 3, indexing="ij"), -1).reshape(1, -1, 3)).reshape(-1, 3)

    def classify(c, lv):
        cl = st.cell_at(lv)
        d = st._sdf_level(st.origin + (c + 0.5) * cl, lv, st.far())
        r = np.float32((0.5 * np.sqrt(3) + 0.5) * cl)  # half diagonal + half a cell for the level's rounding
        return d < -r, d <= r

    if spacing is None:
        if count is None:
            raise ValueError("give spacing or count")
        full, near = classify(cells, top)  # the volume by a quick Monte Carlo over the cells near or inside
        cand = cells[near]
        if not len(cand):
            raise ValueError("the store has no inside to fill with particles")
        q = st.origin + (cand[rng.integers(0, len(cand), 20_000)] + rng.random((20_000, 3))) * ct
        vol = max(float((st.sample_sdf(q) < 0).mean()), 1e-6) * len(cand) * ct**3
        spacing = 0.97 * float(np.cbrt(vol / max(int(count), 1)))  # a little dense, thinned to ``count`` below
    if not spacing > 0:
        raise ValueError("spacing must be positive")
    stop = int(np.clip(np.floor(np.log2(max(spacing / st.cell, 1.0))), 0, top))  # level with cell ~ spacing
    per0 = int(np.ceil(st.cell_at(stop) / spacing - 1e-9))
    h = st.cell_at(stop) / per0
    keep = min(1.0, (h / spacing) ** 3)
    out = []

    def fill(c, lv, test):
        cl = st.cell_at(lv)
        per = per0 << (lv - stop)
        sub = np.stack(np.meshgrid(*[np.arange(per)] * 3, indexing="ij"), -1).reshape(-1, 3).astype(np.float64)
        step = max(1, batch // len(sub))
        for s in range(0, len(c), step):
            cc = c[s:s + step]
            p = (st.origin + cc[:, None, :] * cl + (sub[None] + 0.5 + jitter * (rng.random((len(cc), len(sub), 3)) - 0.5)) * h)
            p = p.reshape(-1, 3)
            if keep < 1:
                p = p[rng.random(len(p)) < keep]
            if test:
                parts = [p[k:k + 65536] for k in range(0, len(p), 65536)]
                p = np.concatenate(_map(lambda x: x[st.sample_sdf(x) < 0], parts))
            out.append(p)

    for lv in range(top, stop - 1, -1):
        full, near = classify(cells, lv)
        fill(cells[full], lv, False)
        mixed = cells[near & ~full]
        if lv == stop:
            fill(mixed, lv, True)
        else:
            cells = (mixed[:, None, :] * 2 + _C8[None]).reshape(-1, 3)
    P = np.concatenate(out) if out else np.zeros((0, 3))
    if not len(P):
        raise ValueError("the store has no inside to fill with particles")
    if count is not None and len(P) > count:
        P = P[np.sort(rng.choice(len(P), int(count), replace=False))]
    return Particles(P, np.full(len(P), 0.5 * spacing, np.float32), np.arange(len(P), dtype=np.int64))


# -- strands -------------------------------------------------------------------------------------------------------
def strands(store: B.BrickStore, count: int, length: float, points: int = 16, level: int = 0,
            density: str | None = None, droop: float = 0.0, width: tuple = (40e-6, 10e-6), seed: int = 0):
    """``count`` fibres of ``points`` points, ``length`` long, from roots spread over the surface by area (times
    the custom channel ``density`` when given), growing along the normal and bending down (-z) by ``droop``
    (0: straight; 1: the tip hangs along -z). Returns ``hair.Strands``."""
    from ..hair.strands import Strands

    st = _resolved(store)
    if not st.levels:
        raise ValueError("strands from an assembly: grow them on each referenced store and place them")
    if count < 1 or points < 2:
        raise ValueError("count must be at least 1 and points at least 2")
    rng = np.random.default_rng(seed)
    lv = min(level, len(st.levels) - 1)
    s = surface(st, lv)
    if not len(s):
        raise ValueError("the store has no surface to grow strands on")
    w = (s.cell * s.cell) / np.abs(s.N).sum(1).astype(np.float64)
    if density is not None:
        w = w * np.clip(st.sample(density, s.P, s.N.astype(np.float64), lv)[:, 0], 0, None)
    if w.sum() <= 0:
        raise ValueError(f"channel {density!r} is zero everywhere: no roots")
    pick = rng.choice(len(s), size=int(count), p=w / w.sum())
    n = s.N[pick].astype(np.float64)
    t1 = _perp(n)
    t2 = np.cross(n, t1)
    r = np.sqrt(w[pick] / np.pi)
    ang = rng.random(len(pick)) * 2 * np.pi
    rad = np.sqrt(rng.random(len(pick))) * r
    root = s.P[pick] + (np.cos(ang) * rad)[:, None] * t1 + (np.sin(ang) * rad)[:, None] * t2
    u = np.linspace(0.0, 1.0, points)
    down = np.array([0.0, 0.0, -1.0])
    seg = length / (points - 1)
    pts = np.empty((len(pick), points, 3))
    pts[:, 0] = root
    for i in range(1, points):  # each segment turns from the normal towards -z as u grows
        a = droop * u[i]
        d = (1 - a) * n + a * down
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        pts[:, i] = pts[:, i - 1] + seg * d
    S = len(pick)
    return Strands(points=pts.reshape(-1, 3).astype(np.float32), counts=np.full(S, points, np.int32),
                   width=np.tile(np.linspace(width[0], width[1], points), S).astype(np.float32),
                   normal=np.repeat(t1, points, axis=0).astype(np.float32), kind=np.full(S, "hair", dtype=object),
                   root_tri=np.full((S, 3), -1, np.int64), root_uvw=np.zeros((S, 3), np.float32),
                   ids=np.arange(S, dtype=np.int64))


def _perp(n: np.ndarray) -> np.ndarray:
    a = np.where(np.abs(n[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    p = np.cross(n, a)
    return p / np.linalg.norm(p, axis=1, keepdims=True)


# -- deform views (posing, instances) ------------------------------------------------------------------------------
class Deform:
    """Moves a view made at rest: ``points(P, N)`` -> posed points and unit normals. Subclasses: ``Affine``,
    ``Skin``. Splats keep their radius (a rigid or near-rigid deform; stretch is the renderer's to show)."""

    def points(self, P: np.ndarray, N: np.ndarray | None = None):
        raise NotImplementedError

    def scale(self) -> float:
        """How much the deform scales lengths (1 for posing; an instance's placement may scale)."""
        return 1.0

    def splats(self, sp: Splats) -> Splats:
        P, N = self.points(sp.P, sp.N)
        return Splats(P, N.astype(np.float32), (sp.radius * np.float32(self.scale())).astype(np.float32), sp.colour,
                      sp.brick, sp.opacity, sp.instance)

    def mirrors(self) -> bool:
        """Whether the deform turns space inside out (a negative determinant): faces must be wound back."""
        return False

    def mesh(self, m: Mesh) -> Mesh:
        V, N = self.points(m.V, m.N)
        Q = m.Q[:, ::-1].copy() if self.mirrors() else m.Q
        return Mesh(V, Q, N.astype(np.float32), m.cell * self.scale(), m.brick, m.instance)

    def particles(self, pt: Particles) -> Particles:
        P, _ = self.points(pt.P)
        return Particles(P, pt.pscale, pt.id)

    def strands(self, s):
        from dataclasses import replace

        P, N = self.points(s.points.astype(np.float64), s.normal.astype(np.float64))
        return replace(s, points=P.astype(np.float32), normal=N.astype(np.float32))


@dataclass
class Affine(Deform):
    """One 3x4 (or 4x4) local-to-world transform: an instance placement or a rigid part."""

    xf: np.ndarray

    def __post_init__(self):
        self.xf = np.asarray(self.xf, np.float64)[:3, :4]

    def scale(self) -> float:
        return float(abs(np.linalg.det(self.xf[:, :3])) ** (1 / 3))

    def mirrors(self) -> bool:
        return bool(np.linalg.det(self.xf[:, :3]) < 0)

    def points(self, P, N=None):
        A, t = self.xf[:, :3], self.xf[:, 3]
        P2 = np.asarray(P, np.float64) @ A.T + t
        if N is None:
            return P2, None
        N2 = np.asarray(N, np.float64) @ np.linalg.inv(A)  # normals by the inverse transpose
        return P2, N2 / np.maximum(np.linalg.norm(N2, axis=1, keepdims=True), 1e-20)


@dataclass
class Skin(Deform):
    """Linear blend skinning: ``rest`` and ``pose`` (bones, 3x4 or 4x4) bone-to-world matrices, and per point
    ``weights`` (n, bones), or the name of a store custom channel of width ``bones`` read at the view's rest
    points (``store`` given). Weights are normalised per point; points with none stay put."""

    rest: np.ndarray
    pose: np.ndarray
    weights: np.ndarray | str | None = None
    store: B.BrickStore | None = None
    _M: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        R = _to44(self.rest)
        Pm = _to44(self.pose)
        self._M = np.einsum("bij,bjk->bik", Pm, np.linalg.inv(R))[:, :3, :]  # rest-to-posed per bone

    def _weights(self, P: np.ndarray) -> np.ndarray:
        if self.weights is None:  # no weights: every point stays put
            return np.zeros((len(P), len(self._M)))
        if isinstance(self.weights, str):
            if self.store is None:
                raise ValueError("weights from a channel need the store")
            w = self.store.sample(self.weights, P)
        else:
            w = np.asarray(self.weights, np.float64)
        w = np.clip(np.asarray(w, np.float64).reshape(len(P), -1), 0, None)
        if w.shape[1] != len(self._M):
            raise ValueError(f"{w.shape[1]} weights a point for {len(self._M)} bones")
        return w

    def points(self, P, N=None):
        P = np.asarray(P, np.float64)
        w = self._weights(P)
        tot = w.sum(1, keepdims=True)
        rigid = tot[:, 0] <= 0
        w = np.where(tot > 0, w / np.maximum(tot, 1e-30), 0.0)
        M = np.einsum("nb,bij->nij", w, self._M)  # blended 3x4 per point
        M[rigid] = np.eye(3, 4)
        P2 = np.einsum("nij,nj->ni", M[:, :, :3], P) + M[:, :, 3]
        if N is None:
            return P2, None
        # the blended linear part for normals (inverse transpose is exact for rigid bones; close for blends)
        N2 = np.einsum("nij,nj->ni", M[:, :, :3], np.asarray(N, np.float64))
        return P2, N2 / np.maximum(np.linalg.norm(N2, axis=1, keepdims=True), 1e-20)


class Shell(Deform):
    """A view carried by a tetrahedral shell (a character's posed skin sheet): ``rest`` (v, 3) and ``posed``
    (v, 3) shell vertices, ``tets`` (t, 4) vertex ids. Each point is bound once to the rest tet that holds it
    (the most inside of its nearest tets; points just outside the shell use the nearest and extrapolate) by
    barycentrics, then follows that tet's posed vertices; normals follow the tet's deformation gradient (inverse
    transpose). Bind once with ``bind`` and reuse the binding every frame with new ``posed`` vertices."""

    def __init__(self, rest, tets, posed=None, k: int = 8):
        from scipy.spatial import KDTree

        self.rest = np.asarray(rest, np.float64).reshape(-1, 3)
        self.tets = np.asarray(tets, np.int64).reshape(-1, 4)
        self.posed = self.rest if posed is None else np.asarray(posed, np.float64).reshape(-1, 3)
        self.k = int(min(k, len(self.tets)))
        self._tree = KDTree(self.rest[self.tets].mean(1))
        self._bound: tuple | None = None

    def bind(self, P: np.ndarray):
        """(tet id, barycentrics (n, 4)) of rest points ``P``."""
        P = np.asarray(P, np.float64).reshape(-1, 3)
        _d, cand = self._tree.query(P, self.k)
        cand = np.asarray(cand).reshape(len(P), -1)
        X = self.rest[self.tets[cand]]  # (n, k, 4, 3)
        T = np.swapaxes(X[:, :, 1:] - X[:, :, :1], -1, -2)  # (n, k, 3, 3) columns are edges
        b = np.linalg.solve(T + 1e-30 * np.eye(3), (P[:, None, :] - X[:, :, 0])[..., None])[..., 0]
        bary = np.concatenate([1 - b.sum(-1, keepdims=True), b], -1)  # (n, k, 4)
        best = bary.min(-1).argmax(1)
        rows = np.arange(len(P))
        return cand[rows, best], bary[rows, best]

    def points(self, P, N=None):
        P = np.asarray(P, np.float64).reshape(-1, 3)
        if self._bound is None or len(self._bound[0]) != len(P):
            self._bound = self.bind(P)
        tid, bary = self._bound
        Y = self.posed[self.tets[tid]]  # (n, 4, 3)
        P2 = np.einsum("nk,nki->ni", bary, Y)
        if N is None:
            return P2, None
        X = self.rest[self.tets[tid]]
        Dr = np.swapaxes(X[:, 1:] - X[:, :1], 1, 2)
        Dp = np.swapaxes(Y[:, 1:] - Y[:, :1], 1, 2)
        F = Dp @ np.linalg.inv(Dr)  # deformation gradient per point's tet
        N2 = np.einsum("nji,nj->ni", np.linalg.inv(F), np.asarray(N, np.float64))  # F^-T n
        return P2, N2 / np.maximum(np.linalg.norm(N2, axis=1, keepdims=True), 1e-20)


def _to44(m) -> np.ndarray:
    m = np.asarray(m, np.float64)
    m = m.reshape(-1, m.shape[-2], 4)
    out = np.tile(np.eye(4), (len(m), 1, 1))
    out[:, :3, :] = m[:, :3, :]
    return out


# -- measurement against U0 ----------------------------------------------------------------------------------------
def _timed(fn, *a, **kw):
    t = time.perf_counter()
    out = fn(*a, **kw)
    return out, time.perf_counter() - t


def measure(obj: str = "hard", resolution: int = 512, repeat: int = 3, particles_n: int = 1_000_000,
            fibres: int = 20_000, log=print) -> dict:
    """Time every view of U0's reference object built as bricks (``budget``'s store, with colour tiles), against
    U0's chain on the same object (``docs/unified/u0``), and check the views against the source field."""
    from .baseline import reference_field
    from .budget import procedural, surface_samples

    model = reference_field(obj)
    lo, hi = (np.asarray(b) for b in model.bounds())
    cell = float((hi - lo).max()) / resolution
    log(f"{obj} at {resolution}: building the store ...")
    st = B.BrickStore.from_field(model, cell, name=obj)
    p, f = surface_samples(model, st, cell / 2)
    st.bake_tiles(B.TileChannel("colour", "bc7", 8, encoding="srgb"), p, f, procedural(p, "colour"))
    out: dict = {"format": "orrunfx.unified-views/1", "object": obj, "resolution": resolution, "cell_m": cell,
                 "bricks": len(st.levels[0]), "edge_cells": int(len(st.levels[0].edge_cell)),
                 "machine": {"cpus": os.cpu_count(), "platform": platform.platform(),
                             "python": platform.python_version(), "numpy": np.__version__}}

    def best(fn, *a, **kw):
        ts = []
        r = None
        for _ in range(repeat):
            r, t = _timed(fn, *a, **kw)
            ts.append(t)
        return r, min(ts)

    sp, t = best(splats, st)
    _, t_nocol = best(splats, st, colour=None)
    ss, t_pack = best(sp.store)
    out["splats"] = {"count": len(sp), "seconds": t, "us_per_splat": 1e6 * t / len(sp),
                     "us_per_splat_no_colour": 1e6 * t_nocol / len(sp), "pack_seconds": t_pack,
                     "us_per_splat_with_pack": 1e6 * (t + t_pack) / len(sp), "store_bytes": int(ss.nbytes),
                     "area_m2": sp.area()}
    log(f"  splats: {len(sp):,} in {t:.2f} s = {1e6 * t / len(sp):.2f} us a splat "
        f"({1e6 * (t + t_pack) / len(sp):.2f} with SplatStore packing; no colour {1e6 * t_nocol / len(sp):.2f})")
    d = model.distance(sp.P)
    nt = model.gradient(sp.P)
    nt /= np.linalg.norm(nt, axis=1, keepdims=True)
    ang = np.degrees(np.arccos(np.clip((nt * sp.N).sum(1), -1, 1)))
    out["splats"]["distance_cells"] = {"mean": float(np.abs(d).mean() / cell),
                                       "p99": float(np.percentile(np.abs(d), 99) / cell)}
    out["splats"]["normal_deg"] = {"mean": float(ang.mean()), "p99": float(np.percentile(ang, 99))}
    m, t = best(quads, st)
    tris, t_tri = _timed(m.triangles)
    out["quads"] = {"count": len(m.Q), "vertices": len(m.V), "seconds": t, "us_per_quad": 1e6 * t / len(m.Q),
                    "triangles_seconds": t_tri, "distance_cells_p99": float(np.percentile(np.abs(model.distance(m.V)), 99) / cell),
                    "closed": _closed(m.Q)}
    log(f"  quads: {len(m.Q):,} in {t:.2f} s = {1e6 * t / len(m.Q):.2f} us a quad; triangles +{t_tri:.2f} s")
    pt, t = best(particles, st, count=particles_n)
    inside = model.distance(pt.P) < cell
    out["particles"] = {"count": len(pt), "seconds": t, "us_per_particle": 1e6 * t / len(pt),
                        "inside_fraction": float(inside.mean())}
    log(f"  particles: {len(pt):,} in {t:.2f} s = {1e6 * t / len(pt):.3f} us a particle")
    hs, t = best(strands, st, fibres, 0.02)
    out["strands"] = {"fibres": fibres, "seconds": t, "us_per_fibre": 1e6 * t / fibres}
    log(f"  strands: {fibres:,} in {t:.2f} s")
    bones = 8
    rest = np.tile(np.eye(4), (bones, 1, 1))
    rest[:, 0, 3] = np.linspace(lo[0], hi[0], bones)
    pose = rest.copy()
    ang_b = np.radians(np.linspace(0, 30, bones))
    pose[:, 0, 0], pose[:, 0, 1], pose[:, 1, 0], pose[:, 1, 1] = np.cos(ang_b), -np.sin(ang_b), np.sin(ang_b), np.cos(ang_b)
    x = (sp.P[:, 0] - lo[0]) / (hi[0] - lo[0]) * (bones - 1)
    w = np.maximum(0, 1 - np.abs(x[:, None] - np.arange(bones)[None]))
    sk = Skin(rest, pose, w)
    _, t = best(sk.splats, sp)
    out["pose"] = {"bones": bones, "seconds": t, "us_per_splat": 1e6 * t / len(sp)}
    log(f"  pose (skin, {bones} bones, 2 a point): {1e6 * t / len(sp):.2f} us a splat")
    for lv in range(1, len(st.levels)):
        s2, t = best(splats, st, lv)
        out.setdefault("levels", []).append({"level": lv, "splats": len(s2), "seconds": t})
    u0 = Path(__file__).resolve().parents[3] / "docs" / "unified" / "u0" / f"{obj}-{resolution}.json"
    if u0.exists():
        base = json.loads(u0.read_text())
        conv = {(c["from"], c["to"]): c for c in base["conversions"]}
        chain = (conv[("field", "quads")]["seconds"] + conv[("quads", "triangles")]["seconds"]
                 + conv[("world splats", "SplatStore f32")]["seconds"])
        out["u0_chain"] = {"splats": base["triangles"], "seconds": chain,
                           "us_per_splat": 1e6 * chain / base["triangles"],
                           "pose_us_per_splat": conv[("bound splats", "world splats (pose)")]["ns_per_element"] / 1e3}
    return out


def _closed(Q: np.ndarray) -> bool:
    """Every edge used by exactly two quads, once each way."""
    e = np.stack([Q, np.roll(Q, -1, 1)], -1).reshape(-1, 2)
    fwd = e[:, 0] * (int(Q.max()) + 1) + e[:, 1] if len(Q) else e[:, 0]
    rev = e[:, 1] * (int(Q.max()) + 1) + e[:, 0] if len(Q) else e[:, 0]
    return bool(len(np.unique(fwd)) == len(fwd) and np.isin(fwd, rev).all())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m orrunfx.unified.views", description=__doc__.split("\n\n")[0])
    ap.add_argument("--object", default="hard", choices=("hard", "smooth"))
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", type=Path, help="write the JSON here")
    a = ap.parse_args(argv)
    res = measure(a.object, a.resolution, a.repeat, log=lambda s: print(s, file=sys.stderr))
    text = json.dumps(res, indent=1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
