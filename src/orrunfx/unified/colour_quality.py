# SPDX-License-Identifier: GPL-3.0-or-later
"""Colour quality within budget: ways to bring the flat colour layer up to texture quality (docs/UNIFIED_FIELD.md
"Colour quality").

The colour test (``orrunfx.unified.colour``) settled the layout: each brick the surface crosses holds an r x r
colour tile per facing direction (+x, -x, +y, -y, +z, -z). At the texture's own memory that layer looked like the
texture at half resolution. This measures what closes the gap, on the same props and the same scoring (PSNR in
8-bit sRGB against the texture at fresh random surface points). Each mesh of the prop keeps its own tiles, as each object keeps
its own bricks in the field (one row shows the cost of letting them share):

* **direct bake**: tile texels fitted to the texture by least squares from a dense, even grid of surface points
  (``raster``), instead of averaged from random points. The fit accounts for the bilinear read, so it is the best
  r x r tile for the reader, not a blurred one.
* **block compression**: a 4x4 tile is exactly one GPU compression block. ``bc1`` (8 bytes, 4 colours on a line)
  and ``bc7`` (16 bytes; our own encoder for BC7 mode 6: one colour line with 16 steps and 8-bit endpoints,
  a lower bound on what a full BC7 encoder gets) let denser tiles (texels finer than the texture's) fit in fewer
  bytes than RGB8.
* **adaptive tile size**: per brick and facing, the tile size (1, 2, 4 or 8 texels across, plain or compressed)
  that gives the least error for its bytes (``adaptive``): flat areas take one colour, printed text takes 8x8.
* **residual detail**: a coarse layer (bricks twice as large) plus a detail tile only where the coarse one misses.
* **palette and vector quantisation**: a 256-colour palette for the whole prop (1 byte a texel), and a shared
  "atlas" of 4096 detail patches that tiles point into (mean colour + patch number, 5 bytes a tile).

Every store is scored the same way and timed (seconds to bake, microseconds to read one point in numpy on this
machine: relative costs, not the GPU's). Nothing in the app uses this: ``python -m orrunfx.unified.colour_quality``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from ..core import native

from orrunfx.unified import colour as C

DIRS = C.DIRS
# BC7's 4-bit interpolation weights (of 64)
_BC7_W4 = np.array([0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64], np.float32)
_BC1_W = np.array([0.0, 1.0, 1 / 3, 2 / 3], np.float32)  # palette: e0, e1, 2/3 e0 + 1/3 e1, 1/3 e0 + 2/3 e1
_AX = ((1, 2), (0, 2), (0, 1))  # in-plane axes of each facing axis (as colour._facing)


# -- an even bake grid ----------------------------------------------------------------------------------------------
def raster(parts: list[C.Part], spacing: float, origin: np.ndarray, batch: int = 6_000_000, where: bool = False,
           use_native: bool | None = None):
    """Surface points on an even grid: every triangle is projected along its main axis and sampled at the centres
    of a ``spacing`` grid aligned to ``origin`` (so samples sit evenly inside every tile texel whose size is a
    multiple of ``spacing``). Returns points relative to ``origin`` (float32), part number * 6 + facing (int16),
    colour (float32 0..255, the texture read bilinearly at the point's UV). ``where`` also returns each point's
    triangle (int64, within its part) and barycentric weights (n, 3). The compiled core's ``tile_raster`` walks
    the grid and reads the texture (same bits, same order)."""
    P, D, Cc, T, W = [], [], [], [], []
    for j, pt in enumerate(parts):
        a3, _b3, _c3, cr, area = C._tri_geometry(pt)
        nrm = cr / np.maximum(np.linalg.norm(cr, axis=1), 1e-30)[:, None]
        ax = np.argmax(np.abs(nrm), axis=1)
        face = 2 * ax + (nrm[np.arange(len(nrm)), ax] < 0)
        if native.wants("tile_raster", use_native) and pt.texture.dtype == np.uint8 and pt.texture.ndim == 3:
            p, t, w, c = _raster_native(pt, spacing, origin, ax, area)
            P.append(p)
            D.append((face[t] + DIRS * j).astype(np.int16))
            Cc.append(c)
            if where:
                T.append(t)
                W.append(w)
            continue
        for a in range(3):
            ua, va = _AX[a]
            tri = np.nonzero((area > 0) & (ax == a))[0]
            if len(tri) == 0:
                continue
            V = pt.points[pt.tris[tri]]  # (m, 3 corners, 3)
            G = (V - origin) / spacing - 0.5
            gu, gv = G[..., ua], G[..., va]
            u0, v0 = np.ceil(gu.min(1)).astype(np.int64), np.ceil(gv.min(1)).astype(np.int64)
            nu = np.maximum(np.floor(gu.max(1)).astype(np.int64) - u0 + 1, 0)
            nv = np.maximum(np.floor(gv.max(1)).astype(np.int64) - v0 + 1, 0)
            cnt = nu * nv
            ends = np.cumsum(cnt)
            start = 0
            while start < len(tri):
                stop = max(start + 1, int(np.searchsorted(ends, (ends[start] - cnt[start]) + batch, "right")))
                sl = slice(start, stop)
                start = stop
                c = cnt[sl]
                if c.sum() == 0:
                    continue
                rep = np.repeat(np.arange(len(c)), c)
                k = np.arange(len(rep)) - np.repeat(np.cumsum(c) - c, c)
                iu = u0[sl][rep] + k % nu[sl][rep]
                iv = v0[sl][rep] + k // nu[sl][rep]
                x0, y0 = gu[sl, 0][rep], gv[sl, 0][rep]
                e1x, e1y = gu[sl, 1][rep] - x0, gv[sl, 1][rep] - y0
                e2x, e2y = gu[sl, 2][rep] - x0, gv[sl, 2][rep] - y0
                det = e1x * e2y - e1y * e2x
                px, py = iu - x0, iv - y0
                with np.errstate(divide="ignore", invalid="ignore"):
                    l1 = (px * e2y - py * e2x) / det
                    l2 = (e1x * py - e1y * px) / det
                l0 = 1.0 - l1 - l2
                ok = (l0 >= 0) & (l1 >= 0) & (l2 >= 0) & (det != 0)
                rep, l0, l1, l2 = rep[ok], l0[ok, None], l1[ok, None], l2[ok, None]
                t = tri[sl][rep]
                tv = pt.tris[t]
                p = l0 * pt.points[tv[:, 0]] + l1 * pt.points[tv[:, 1]] + l2 * pt.points[tv[:, 2]]
                uv = l0 * pt.uv[tv[:, 0]] + l1 * pt.uv[tv[:, 1]] + l2 * pt.uv[tv[:, 2]]
                P.append((p - origin).astype(np.float32))
                D.append((face[t] + DIRS * j).astype(np.int16))
                Cc.append(C.bilinear(pt.texture, uv).astype(np.float32))
                if where:
                    T.append(t)
                    W.append(np.concatenate([l0, l1, l2], 1))
    if where:
        return np.concatenate(P), np.concatenate(D), np.concatenate(Cc), np.concatenate(T), np.concatenate(W)
    return np.concatenate(P), np.concatenate(D), np.concatenate(Cc)


def _raster_native(pt: C.Part, spacing: float, origin: np.ndarray, ax: np.ndarray, area: np.ndarray):
    """One part's grid through ``tile_raster``: the per-triangle set-up is the numpy code's, the per-point walk
    and texture read are compiled. Triangles go in the twin's order (by main axis, then triangle number)."""
    gus, gvs, boxes, tris = [], [], [], []
    for a in range(3):
        ua, va = _AX[a]
        tri = np.nonzero((area > 0) & (ax == a))[0]
        if len(tri) == 0:
            continue
        V = pt.points[pt.tris[tri]]
        G = (V - origin) / spacing - 0.5
        gu, gv = G[..., ua], G[..., va]
        u0, v0 = np.ceil(gu.min(1)).astype(np.int64), np.ceil(gv.min(1)).astype(np.int64)
        nu = np.maximum(np.floor(gu.max(1)).astype(np.int64) - u0 + 1, 0)
        nv = np.maximum(np.floor(gv.max(1)).astype(np.int64) - v0 + 1, 0)
        gus.append(gu)
        gvs.append(gv)
        boxes.append(np.stack([u0, v0, nu, nv], 1))
        tris.append(tri)
    if not tris:
        nc = pt.texture.shape[2]
        return (np.zeros((0, 3), np.float32), np.zeros(0, np.int64), np.zeros((0, 3)),
                np.zeros((0, nc), np.float32))
    f64 = np.float64
    core = native._core
    assert core is not None
    return core.tile_raster(
        np.ascontiguousarray(np.concatenate(gus), f64), np.ascontiguousarray(np.concatenate(gvs), f64),
        np.ascontiguousarray(np.concatenate(boxes), np.int64), np.ascontiguousarray(np.concatenate(tris), np.int64),
        np.ascontiguousarray(pt.points, f64), np.ascontiguousarray(pt.uv, f64), np.ascontiguousarray(pt.tris, np.int64),
        [float(x) for x in np.broadcast_to(np.asarray(origin, f64), (3,))], np.ascontiguousarray(pt.texture))


# -- tiles ----------------------------------------------------------------------------------------------------------
def lsq(idx: np.ndarray, w: np.ndarray, c: np.ndarray, x0: np.ndarray, iters: int, lam_rel: float, r2: int,
        use_native: bool | None = None) -> np.ndarray:
    """``_lsq`` for tiles of ``r2`` texels (the compiled core when it has ``tile_lsq``); ``x0`` is not changed."""
    return _lsq(idx, w, c, np.array(x0, np.float32), iters, lam_rel, r2=r2, use_native=use_native)


def _bilerp(tx: np.ndarray, ty: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray]:
    """The 4 texels (index in an r x r tile, row-major) and weights a bilinear read clamped to the tile uses."""
    x, y = np.clip(tx - 0.5, 0, r - 1), np.clip(ty - 0.5, 0, r - 1)
    x0, y0 = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, r - 1), np.minimum(y0 + 1, r - 1)
    fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
    idx = np.stack([y0 * r + x0, y0 * r + x1, y1 * r + x0, y1 * r + x1], 1)
    w = np.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy], 1)
    return idx, w


def _lsq(idx: np.ndarray, w: np.ndarray, c: np.ndarray, x0: np.ndarray, iters: int, lam_rel: float,
         r2: int | None = None, use_native: bool | None = None) -> np.ndarray:
    """Texel values x minimising |A x - c|^2 + lam |x - x0|^2, A the bilinear read (4 weights a row); Jacobi
    preconditioned conjugate gradients, the three channels at once. With ``r2`` (texels a tile, every row's 4
    texels in one tile) the compiled core solves it tile by tile (``tile_lsq``, same iteration)."""
    n, m = len(idx), len(x0)
    diag = np.bincount(idx.ravel(), (w * w).ravel(), minlength=m).astype(np.float32)
    lam = np.float32(lam_rel * float(np.median(diag[diag > 0]))) if (diag > 0).any() else np.float32(0)
    if r2 and native.wants("tile_lsq", use_native):
        core = native._core
        assert core is not None
        return core.tile_lsq(np.ascontiguousarray(idx, np.int32), np.ascontiguousarray(w, np.float32),
                             np.ascontiguousarray(c, np.float32), np.ascontiguousarray(x0, np.float32), int(r2),
                             int(iters), float(lam))
    A = sp.csr_matrix((w.ravel(), idx.ravel(), np.arange(0, 4 * n + 1, 4)), shape=(n, m))
    At = A.T  # a transposed view, no copy
    pre = (1.0 / (diag + lam))[:, None].astype(np.float32)
    del diag
    x = x0  # updated in place (the caller's start values are not used again)
    r = (At @ c + lam * x0) - (At @ (A @ x) + lam * x)
    z = r * pre
    p = z.copy()
    rz = (r * z).sum(0)
    for _ in range(iters):
        Ap = At @ (A @ p) + lam * p
        alpha = (rz / np.maximum((p * Ap).sum(0), 1e-30)).astype(np.float32)
        x += alpha * p
        r -= alpha * Ap
        del Ap
        z = r * pre
        rz_new = (r * z).sum(0)
        p *= (rz_new / np.maximum(rz, 1e-30)).astype(np.float32)
        p += z
        del z
        rz = rz_new
    return x


class Tiles:
    """r x r colour tiles in bricks of side ``L`` (coordinates relative to the shared origin), one per brick and
    facing the surface takes there. ``fit`` bakes them from samples by least squares (``iters`` = 0: plain
    average of the samples in each texel, as the colour test did). ``img`` is (tiles, r*r, 3) float32."""

    def __init__(self, L: float, r: int):
        self.L, self.r = float(L), int(r)

    def coords(self, p: np.ndarray, d: np.ndarray):
        """Tile key and in-tile texel coordinates. ``d`` is the facing, plus 6 x the part number when parts
        keep their own tiles (``part * 6 + facing``, as ``raster`` returns it)."""
        g = p / np.float32(self.L)
        b = np.floor(g).astype(np.int64)
        return self._key(b, d), *self._texel(g - b, d)

    @staticmethod
    def _key(b: np.ndarray, d: np.ndarray) -> np.ndarray:
        """Brick and facing as one number; -1 (no tile) for a brick outside the grid's 2^17 bricks a side."""
        key = (((b[:, 0] << 34) | (b[:, 1] << 17) | b[:, 2]) << 10) | d.astype(np.int64)
        return np.where(((b >= 0) & (b < 1 << 17)).all(1), key, -1)

    def _texel(self, local: np.ndarray, d: np.ndarray):
        a = (d % DIRS) // 2
        rows = np.arange(len(local))
        ua = np.array([u for u, _ in _AX])[a]
        va = np.array([v for _, v in _AX])[a]
        return local[rows, ua] * self.r, local[rows, va] * self.r

    def fit(self, p, d, c, iters: int = 30, lam_rel: float = 0.02, keys: np.ndarray | None = None,
            use_native: bool | None = None) -> Tiles:
        """Bake the tiles from samples ``p`` (relative to the grid origin), facings ``d`` and values ``c``. Without
        given ``keys``, the compiled core's ``tile_fit_prep`` does the set-up (same bits)."""
        if keys is None and native.wants("tile_fit_prep", use_native) and np.asarray(c).shape[1:] == (3,):
            r2 = self.r * self.r
            core = native._core
            assert core is not None
            self.keys, idx, w, avg, filled = core.tile_fit_prep(
                np.ascontiguousarray(p, np.float32), np.ascontiguousarray(d, np.int64),
                np.ascontiguousarray(c, np.float32), float(np.float32(self.L)), self.r)
            x0 = C._dilate(avg.reshape(-1, self.r, self.r, 3), filled.reshape(-1, self.r, self.r)).reshape(-1, 3)
            if iters:
                x0 = _lsq(idx, w, np.asarray(c, np.float32), x0, iters, lam_rel, r2=r2)
            self.img = np.clip(x0, 0, 255).reshape(-1, r2, 3)
            return self
        key, tx, ty = self.coords(p, d)
        assert (key >= 0).all(), "samples outside the brick grid"
        self.keys = np.unique(key) if keys is None else keys
        inv = C._find(self.keys, key)
        assert (inv >= 0).all(), "samples outside the given tiles"
        r2 = self.r * self.r
        m = len(self.keys) * r2
        near = inv * r2 + np.clip(np.floor(ty), 0, self.r - 1).astype(np.int64) * self.r + \
            np.clip(np.floor(tx), 0, self.r - 1).astype(np.int64)
        cnt = np.bincount(near, minlength=m).astype(np.float32)
        avg = np.stack([np.bincount(near, c[:, i], minlength=m) for i in range(3)], 1) / np.maximum(cnt, 1)[:, None]
        avg = C._dilate(avg.astype(np.float32).reshape(-1, self.r, self.r, 3), cnt.reshape(-1, self.r, self.r) > 0)
        x0 = avg.reshape(m, 3).astype(np.float32)
        if iters:
            idx, w = _bilerp(tx, ty, self.r)
            idx = idx + (inv * r2).astype(np.int32)[:, None]
            x0 = _lsq(idx, w, c.astype(np.float32), x0, iters, lam_rel, r2=r2)
        self.img = np.clip(x0, 0, 255).reshape(-1, r2, 3)
        return self

    def where(self, p, d):
        """Tile number of each point and its 4 texel indices and weights. A point whose own brick has no tile for
        its facing (the bake grid missed a sliver of surface there) reads the edge of the nearest neighbouring
        brick's tile of the same facing; -1 only if none of the 26 has one."""
        g = p / np.float32(self.L)
        b = np.floor(g).astype(np.int64)
        local = g - b
        i = C._find(self.keys, self._key(b, d))
        miss = np.nonzero(i < 0)[0]
        if len(miss):
            offs = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z])
            lm = local[miss].astype(np.float64)
            gap = np.where(offs[None] > 0, 1 - lm[:, None], np.where(offs[None] < 0, lm[:, None], 0.0))
            order = np.argsort((gap**2).sum(2), 1, kind="stable")
            for k in range(len(offs)):
                left = i[miss] < 0
                if not left.any():
                    break
                m = miss[left]
                o = offs[order[left, k]]
                j = C._find(self.keys, self._key(b[m] + o, d[m]))
                hit = j >= 0
                i[m[hit]] = j[hit]
                local[m[hit]] -= o[hit]
        tx, ty = self._texel(local, d)
        idx, w = _bilerp(tx, ty, self.r)
        return i, idx, w

    @staticmethod
    def read(img: np.ndarray, i, idx, w) -> np.ndarray:
        t = np.maximum(i, 0)
        out = np.einsum("nk,nkc->nc", w, img[t[:, None], idx])
        out[i < 0] = img.reshape(-1, 3).mean(0)  # no tile anywhere near: the prop's mean colour
        return out

    def __call__(self, p, d, img=None) -> np.ndarray:
        return self.read(self.img if img is None else img, *self.where(p, d))


# -- block compression ----------------------------------------------------------------------------------------------
def to_blocks(img: np.ndarray, r: int) -> np.ndarray:
    """(tiles, r*r, 3) tiles to (blocks, 16, 3) 4x4 blocks (r a multiple of 4)."""
    n, k = len(img), r // 4
    return img.reshape(n, k, 4, k, 4, 3).transpose(0, 1, 3, 2, 4, 5).reshape(n * k * k, 16, 3)


def from_blocks(blocks: np.ndarray, r: int) -> np.ndarray:
    k = r // 4
    n = len(blocks) // (k * k)
    return blocks.reshape(n, k, k, 4, 4, 3).transpose(0, 1, 3, 2, 4, 5).reshape(n, r * r, 3)


def _seq(a: np.ndarray, axis: int) -> np.ndarray:
    """Sum along ``axis`` one element after another: the compiled codecs' order (numpy's pairwise sums and einsum
    don't have a fixed one), so encoders give the same bits with and without the core."""
    a = np.moveaxis(np.asarray(a), axis, 0)
    out = a[0].copy()
    for k in range(1, len(a)):
        out = out + a[k]
    return out


def _dot3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Dot products over the last axis (3 channels) as ``(x + y) + z``."""
    return (a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]) + a[..., 2] * b[..., 2]


def _line(b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ends of each block's principal colour line (through the mean, over the range of its texels). Sums in a
    fixed order (``_seq``, ``_dot3``), as the compiled BC7 encoder does."""
    mu = _seq(b, 1) / 16
    dev = b - mu[:, None]
    cov = np.stack([np.stack([_seq(dev[:, :, i] * dev[:, :, j], 1) for j in range(3)], 1) for i in range(3)], 1)
    v = np.tile(np.array([0.577, 0.577, 0.577], np.float32), (len(b), 1))
    for _ in range(8):
        v = _dot3(cov, v[:, None, :])
        v = v / np.maximum(np.sqrt(_dot3(v, v)), np.float32(1e-12))[:, None]
    t = _dot3(dev, v[:, None, :])
    return mu + t.min(1)[:, None] * v, mu + t.max(1)[:, None] * v


def _ls_ends(b, t):
    """Least-squares ends e0, e1 for texels b = (1 - t) e0 + t e1 with the given t (n, 16); sums in a fixed
    order (``_seq``)."""
    a, bb = 1 - t, t
    m00, m01, m11 = _seq(a * a, 1), _seq(a * bb, 1), _seq(bb * bb, 1)
    r0, r1 = _seq(a[..., None] * b, 1), _seq(bb[..., None] * b, 1)
    det = m00 * m11 - m01 * m01
    ok = np.abs(det) > np.float32(1e-6)
    det = np.where(ok, det, np.float32(1.0))[:, None]
    e0 = (m11[:, None] * r0 - m01[:, None] * r1) / det
    e1 = (m00[:, None] * r1 - m01[:, None] * r0) / det
    mean = _seq(b, 1) / 16
    return np.where(ok[:, None], e0, mean), np.where(ok[:, None], e1, mean)


def _encode(b: np.ndarray, quant, palette) -> np.ndarray:
    """Shared encoder loop: line ends, quantised, nearest palette entry per texel, then the ends refitted to the
    chosen entries and quantised again; per block the better of the two. Returns decoded blocks."""
    best, best_err = np.zeros_like(b), np.full(len(b), np.inf, np.float32)
    e0, e1 = _line(b)
    for _ in range(3):
        q0, q1 = quant(e0), quant(e1)
        pal, tw = palette(q0, q1)  # (n, P, 3), (P,)
        dist = ((b[:, :, None, :] - pal[:, None, :, :]) ** 2).sum(-1)
        k = dist.argmin(2)
        dec = np.take_along_axis(pal, k[..., None], 1)
        err = ((dec - b) ** 2).sum((1, 2))
        better = err < best_err
        best[better], best_err[better] = dec[better], err[better]
        e0, e1 = _ls_ends(b, tw[k])
    return best


def _q565(e):
    lv = np.array([31, 63, 31], np.float32)
    q = np.clip(np.round(np.clip(e, 0, 255) * lv / 255), 0, lv)
    bits = np.array([5, 6, 5])
    qi = q.astype(np.int32)
    return ((qi << (8 - bits)) | (qi >> (2 * bits - 8))).astype(np.float32)  # expanded to 8 bit as decoders do


def _pal_bc1(q0, q1):
    pal = q0[:, None, :] * (1 - _BC1_W)[None, :, None] + q1[:, None, :] * _BC1_W[None, :, None]
    return pal, _BC1_W


def _q7p(e):
    """BC7 mode 6 endpoint: 7 bits a channel plus one shared parity bit, i.e. 8-bit values whose low bits agree."""
    e = np.clip(e, 0, 255)
    best, best_err = np.zeros_like(e), np.full(len(e), np.inf)
    for p in (0, 1):
        v = np.clip(np.round((e - p) / 2), 0, 127) * 2 + p
        err = _dot3(v - e, v - e)
        m = err < best_err
        best[m], best_err[m] = v[m], err[m]
    return best.astype(np.float32)


def _pal_bc7(q0, q1):
    w = _BC7_W4
    pal = np.floor(((64 - w)[None, :, None] * q0[:, None, :] + w[None, :, None] * q1[:, None, :] + 32) / 64)
    return pal.astype(np.float32), w / 64


def bc1(blocks: np.ndarray, chunk: int = 200_000) -> np.ndarray:
    """Blocks (n, 16, 3) as a BC1 encoder would store them (8 bytes a block), decoded back."""
    return np.concatenate([_encode(blocks[i:i + chunk].astype(np.float32), _q565, _pal_bc1)
                           for i in range(0, len(blocks), chunk)])


def bc7(blocks: np.ndarray, chunk: int = 100_000) -> np.ndarray:
    """Blocks (n, 16, 3) as BC7 mode 6 stores them (16 bytes a block), decoded back. A full BC7 encoder also tries
    the two- and three-line modes, so this is the floor of what BC7 (and ASTC 4x4, the same 8 bits a texel) gives."""
    return np.concatenate([_encode(blocks[i:i + chunk].astype(np.float32), _q7p, _pal_bc7)
                           for i in range(0, len(blocks), chunk)])


CODECS = {"rgb8": (None, 48), "bc1": (bc1, 8), "bc7": (bc7, 16)}  # bytes per 16 texels


def compress(img: np.ndarray, r: int, codec: str) -> tuple[np.ndarray, int]:
    """Tiles through a codec: decoded tiles and their bytes."""
    fn, per16 = CODECS[codec]
    nbytes = len(img) * r * r * per16 // 16
    if fn is None:
        return np.round(img), nbytes
    return from_blocks(fn(to_blocks(img, r)), r), nbytes


# -- palette and vector quantisation ----------------------------------------------------------------------------------
def kmeans(x: np.ndarray, k: int, iters: int, seed: int = 0, chunk: int = 16384) -> tuple[np.ndarray, np.ndarray]:
    """Plain Lloyd k-means: centres (k, dim) and each row's centre."""
    rng = np.random.default_rng(seed)
    x = x.astype(np.float32)
    cen = x[rng.choice(len(x), size=min(k, len(x)), replace=False)].copy()
    lab = np.zeros(len(x), np.int64)
    for it in range(iters + 1):
        cc = (cen * cen).sum(1)
        for s in range(0, len(x), chunk):
            xs = x[s:s + chunk]
            lab[s:s + chunk] = (cc[None, :] - 2 * xs @ cen.T).argmin(1)
        if it == iters:
            break
        cnt = np.bincount(lab, minlength=len(cen)).astype(np.float32)
        tot = np.zeros_like(cen)
        np.add.at(tot, lab, x)
        empty = cnt == 0
        cen[~empty] = tot[~empty] / cnt[~empty, None]
        if empty.any():  # restart empty centres on random rows
            cen[empty] = x[rng.choice(len(x), size=int(empty.sum()), replace=False)]
    return cen, lab


def palette(img: np.ndarray, k: int = 256, iters: int = 12) -> tuple[np.ndarray, int]:
    """One palette of k colours for the whole prop, 1 byte a texel."""
    flat = img.reshape(-1, 3)
    rng = np.random.default_rng(1)
    fit = flat[rng.choice(len(flat), size=min(len(flat), 1_000_000), replace=False)]
    cen, _ = kmeans(fit, k, iters)
    cen = np.round(cen)
    cc = (cen * cen).sum(1)
    lab = np.concatenate([(cc[None] - 2 * flat[s:s + 65536] @ cen.T).argmin(1) for s in range(0, len(flat), 65536)])
    return cen[lab].reshape(img.shape), img.shape[0] * img.shape[1] + k * 3


def patch_atlas(img: np.ndarray, k: int = 4096, iters: int = 8) -> tuple[np.ndarray, int]:
    """Shared detail atlas: every 4x4 tile is its mean colour (3 bytes) plus the number (2 bytes) of the nearest
    of k mean-free 4x4 patches learned from the prop (k * 48 bytes, shared)."""
    mean = np.round(img.mean(1, keepdims=True))
    shape = (img - mean).reshape(len(img), -1)
    cen, lab = kmeans(shape, k, iters)
    cen = np.round(cen)
    return np.clip(mean + cen[lab].reshape(img.shape), 0, 255), len(img) * 5 + len(cen) * 48


# -- choosing per tile ----------------------------------------------------------------------------------------------
class Choice:
    """Per tile, one of several options (each a decoded tile image with its bytes, all over the same tiles), picked
    to minimise error + lam * bytes on the bake samples. Plus one header byte a tile for the choice."""

    def __init__(self, options: Sequence[tuple[str, Tiles | None, np.ndarray | None, int]], keys: np.ndarray, sel_where, sel_c,
                 base=None):
        self.options, self.keys = options, keys
        self.per_tile = np.array([nbytes / len(keys) for _n, _t, _img, nbytes in options])
        n = len(keys)
        self.sse = np.zeros((len(options), n))
        tiles = None
        for j, (_name, layer, img, _b) in enumerate(options):
            i, idx, w = sel_where[j]
            got = Tiles.read(img, i, idx, w) if img is not None else 0.0
            if base is not None:
                got = got + base
            self.sse[j] = np.bincount(i, ((got - sel_c) ** 2).sum(1), minlength=n)
            tiles = i
        self.tiles = tiles

    def pick(self, lam: float) -> tuple[np.ndarray, float]:
        cost = self.sse + lam * self.per_tile[:, None]
        ch = cost.argmin(0)
        nbytes = float(self.per_tile[ch].sum()) + len(self.keys)
        return ch, nbytes


# -- measuring -----------------------------------------------------------------------------------------------------
def _psnr(got: np.ndarray, want: np.ndarray) -> dict:
    err = np.abs(np.clip(got, 0, 255) - want)
    mse = float(np.mean(err**2))
    return {"psnr_db": 10 * math.log10(255.0**2 / max(mse, 1e-12)), "p99_error": float(np.percentile(err.max(1), 99))}


class _Clock:
    def __init__(self):
        self.t = time.perf_counter()

    def lap(self) -> float:
        t, self.t = self.t, time.perf_counter()
        return self.t - t


def _read_time(fn, n: int) -> float:
    """Microseconds a point for a read over n points (best of 2)."""
    best = math.inf
    for _ in range(2):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best / n * 1e6


def measure(parts: list[C.Part], test: int = 500_000, seed: int = 0, per_texel: int = 4,
            steps=(1.0, 0.75, 0.5), lams=(0.3, 1, 3, 10, 30, 100), log=print, partial=None) -> dict:
    """Every candidate on one prop. Tile texels are ``step`` texture texels across (4x4 tiles in bricks of 4 tile
    texels); the bake grid has ``per_texel`` samples along a texture texel."""
    rng = np.random.default_rng(seed)
    t = C.texel_size(parts)
    te = C.sample(parts, test, rng)
    lo = np.min([pt.points.min(0) for pt in parts], 0)
    origin = np.floor(lo / (16 * t)) * 16 * t - 32 * t  # every brick size used here divides 16 texels
    tp = (te.p - origin).astype(np.float32)
    td, _u, _v = C._facing(te.n)
    td = (td + DIRS * te.part).astype(np.int16)  # each part keeps its own tiles, as each object its own bricks
    want = te.c
    clock = _Clock()
    P, D, Cc = raster(parts, t / per_texel, origin)
    bake_grid_s = clock.lap()
    log(f"bake grid: {len(P):,} points in {bake_grid_s:.1f} s")
    surface_texels = C.surface_area(parts) / t**2
    rows: list[dict] = []
    rng_sel = np.random.default_rng(seed + 1)
    sel = rng_sel.choice(len(P), size=min(len(P), 3_000_000), replace=False)

    def row(store, step, nbytes, got, extra=None, read_us=None, bake_s=None):
        rows.append({"store": store, "step": step, "bytes": int(nbytes), "bits_per_texel": 8 * nbytes / surface_texels,
                     **_psnr(got, want), "read_us": read_us, "bake_s": bake_s, **(extra or {})})
        log(f"{store:38s} step {step:<5} {nbytes / 1e6:8.2f} MB {8 * nbytes / surface_texels:6.2f} b/texel "
            f"{rows[-1]['psnr_db']:6.2f} dB" + (f" read {read_us:.2f} us" if read_us else ""))
        if partial:
            partial(rows)

    # the texture itself, as shipped and through each codec (what a game would load)
    for codec in ("rgb8", "bc1", "bc7"):
        clock.lap()
        tex = {}
        nbytes = 0
        for pt in parts:
            if id(pt.texture) in tex:
                continue
            im = pt.texture.astype(np.float32)
            h, w = im.shape[:2]
            blocks = im.reshape(h // 4, 4, w // 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 3)
            fn, per16 = CODECS[codec]
            dec = blocks if fn is None else fn(blocks)
            nbytes += len(blocks) * per16
            tex[id(pt.texture)] = dec.reshape(h // 4, w // 4, 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(h, w, 3)
        got = np.zeros_like(want)
        for j, pt in enumerate(parts):
            m = te.part == j
            got[m] = C.bilinear(tex[id(pt.texture)], te.uv[m])
        row(f"texture {codec}", 1.0, nbytes, got, bake_s=clock.lap())
    half = C.TextureColour(parts, 2)
    row("texture rgb8 half size", 2.0, half.nbytes, half.score_on(te))

    layers: dict[float, Tiles] = {}
    for step in steps:
        L = 4 * step * t
        for iters, name in ((0, "averaged"), (30, "fitted")):
            clock.lap()
            layer = Tiles(L, 4).fit(P, D, Cc, iters=iters)
            bake = clock.lap()
            where = layer.where(tp, td)
            own = float((C._find(layer.keys, layer.coords(tp, td)[0]) >= 0).mean())
            read_us = _read_time(lambda: Tiles.read(layer.img, *where), len(tp)) + \
                _read_time(lambda: layer.where(tp, td), len(tp))
            for codec in ("rgb8", "bc1", "bc7") if iters else ("rgb8",):
                clock.lap()
                img, nbytes = compress(layer.img, 4, codec)
                row(f"flat 4x4 {name} {codec}", step, nbytes, Tiles.read(img, *where),
                    {"tiles": len(layer.keys), "own_tile": own, "no_tile": float((where[0] < 0).mean())},
                    read_us=read_us, bake_s=bake + clock.lap())
            if iters and step in steps[:2]:  # kept for the palette, atlas and adaptive rows
                layers[step] = layer
            del layer
        del where

    if len(parts) > 1:  # what keeping parts apart is worth: all parts sharing one set of tiles
        clock.lap()
        shared = Tiles(4 * t, 4).fit(P, D % DIRS, Cc)
        row("flat 4x4 fitted rgb8, parts share tiles", 1.0, len(shared.keys) * 48, shared(tp, td % DIRS),
            {"tiles": len(shared.keys)}, bake_s=clock.lap())
        del shared

    # palette and patch atlas on the texel-sized fitted layer
    for step in steps[:2]:
        layer = layers[step]
        where = layer.where(tp, td)
        clock.lap()
        img, nbytes = palette(layer.img)
        row("palette 256 (1 byte a texel)", step, nbytes, Tiles.read(img, *where), bake_s=clock.lap())
        img, nbytes = patch_atlas(layer.img)
        row("patch atlas 4096 (5 bytes a tile)", step, nbytes, Tiles.read(img, *where), bake_s=clock.lap())

    # adaptive tile size: bricks of 4 texels, tiles of 1, 2, 4 or 8 texels across
    clock.lap()
    L = 4 * t
    keys = layers[1.0].keys
    opts = []
    for r in (1, 2, 4, 8):
        layer = layers[1.0] if r == 4 else Tiles(L, r).fit(P, D, Cc, keys=keys)
        codecs = ("rgb8",) if r < 4 else ("bc1", "bc7")
        for codec in codecs:
            img, nbytes = compress(layer.img, r, codec)
            opts.append((f"{r}x{r} {codec}", layer, img, nbytes))
    sel_where = [o[1].where(P[sel], D[sel]) for o in opts]
    choice = Choice(opts, keys, sel_where, Cc[sel])
    del sel_where
    test_where = [o[1].where(tp, td) for o in opts]
    preds = np.stack([Tiles.read(o[2], *w) for o, w in zip(opts, test_where, strict=True)])
    test_tile = test_where[0][0]
    bake = clock.lap()
    for lam in lams:
        ch, nbytes = choice.pick(lam)
        pick = ch[np.maximum(test_tile, 0)]
        got = preds[pick, np.arange(len(tp))]
        share = {o[0]: float((ch == j).mean()) for j, o in enumerate(opts)}
        row(f"adaptive tile size (lam {lam})", 1.0, nbytes, got, {"lam": lam, "share": share}, bake_s=bake)
    # timing of the adaptive read: group the points by chosen option, read each group from its own tiles
    ch, _ = choice.pick(lams[len(lams) // 2])

    def adaptive_read():
        i = C._find(keys, opts[0][1].coords(tp, td)[0])
        pick = ch[np.maximum(i, 0)]
        out = np.empty((len(tp), 3), np.float32)
        for j, (_n, layer, img, _b) in enumerate(opts):
            m = pick == j
            if m.any():
                out[m] = layer(tp[m], td[m], img)
        return out

    adaptive_us = _read_time(adaptive_read, len(tp))
    rows[-1]["read_us"] = adaptive_us
    for rw in rows:
        if rw["store"].startswith("adaptive"):
            rw["read_us"] = adaptive_us
    del preds, test_where

    # residual detail: coarse layer (bricks of 8 texels, 4x4 tiles of 2 texels, BC7) + detail tiles at 1 texel
    clock.lap()
    coarse = Tiles(8 * t, 4).fit(P, D, Cc)
    cimg, cbytes = compress(coarse.img, 4, "bc7")
    resid = Cc - coarse(P, D, cimg)
    detail = Tiles(L, 4).fit(P, D, resid + 128.0, keys=keys)
    dopts: list[tuple[str, Tiles | None, np.ndarray | None, int]] = [("none", None, None, 0)]
    dimgs = []
    for codec in ("bc1", "bc7"):
        img, nbytes = compress(detail.img, 4, codec)
        dimgs.append(img - 128.0)
        dopts.append((f"detail {codec}", detail, dimgs[-1], nbytes))
    dsel = detail.where(P[sel], D[sel])
    base_sel = coarse(P[sel], D[sel], cimg)
    rchoice = Choice(dopts, keys, [dsel] * len(dopts), Cc[sel], base=base_sel)
    del dsel, base_sel, resid
    base_test = coarse(tp, td, cimg)
    dwhere = detail.where(tp, td)
    dpred = [np.zeros_like(base_test)] + [Tiles.read(img, *dwhere) for img in dimgs]
    bake = clock.lap()
    for lam in lams:
        ch, nbytes = rchoice.pick(lam)
        pick = ch[np.maximum(dwhere[0], 0)]
        got = base_test + np.stack(dpred)[pick, np.arange(len(tp))]
        share = {o[0]: float((ch == j).mean()) for j, o in enumerate(dopts)}
        row(f"coarse + detail where needed (lam {lam})", 1.0, nbytes + cbytes, got,
            {"lam": lam, "share": share, "coarse_bytes": cbytes}, bake_s=bake)

    return {"format": "orrunfx.unified-colour-quality/1", "texel_m": t, "surface_texels": surface_texels,
            "texture_bytes": C.texture_bytes(parts), "bake_points": int(len(P)), "bake_grid_s": bake_grid_s,
            "per_texel": per_texel, "test_points": test, "rows": rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m orrunfx.unified.colour_quality",
                                 description=__doc__.split("\n\n")[0])
    ap.add_argument("gltf", help="a .gltf with base-colour textures")
    ap.add_argument("--out", help="write the JSON here")
    ap.add_argument("--test", type=int, default=500_000)
    ap.add_argument("--per-texel", type=int, default=4, help="bake grid samples along one texture texel")
    ap.add_argument("--lams", type=float, nargs="+", default=[0.3, 1, 3, 10, 30, 100],
                    help="error-per-byte weights for the per-tile choices (smaller = more bytes, less error)")
    ap.add_argument("--steps", type=float, nargs="+", default=[1.0, 0.75, 0.5],
                    help="tile texel sizes in texture texels (the first is also the adaptive layer's)")
    a = ap.parse_args(argv)
    def partial(rows):  # keep what is measured so far, for long runs
        if a.out:
            Path(a.out).with_suffix(".partial.json").write_text(json.dumps(rows, indent=1) + "\n")

    result = measure(C.load_gltf(a.gltf), test=a.test, per_texel=a.per_texel, lams=tuple(a.lams),
                     steps=tuple(a.steps), log=lambda s: print(s, file=sys.stderr), partial=partial)
    if a.out:
        Path(a.out).with_suffix(".partial.json").unlink(missing_ok=True)
    result["prop"] = Path(a.gltf).stem
    text = json.dumps(result, indent=1)
    if a.out:
        Path(a.out).write_text(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
