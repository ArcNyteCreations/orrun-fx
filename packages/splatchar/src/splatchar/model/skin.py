# SPDX-License-Identifier: GPL-3.0-or-later
"""Soft-skinned fields (hands-on R2b): a field bent by weighted bones, kept as a field.

A rig poses hard parts by moving whole shapes, so they stay exact. A soft part (a tentacle, a rubber boot over a
knee) bends: each rest point ``q`` moves by its bones' transforms blended by its weights,

    linear blend (LBS):      p = sum_b w_b(q) (R_b q + t_b)
    dual quaternion (DQ):    p = the rigid motion of the normalised, sign-aligned blend of the bones' dual quaternions

A ``skin`` recipe node ({child, skin: store id}) evaluates its child at the rest point of each posed point, found by
Newton steps on the blended map started from every bone that could hold it. The rest field's distance is then
carried across: exact where the bones move the point rigidly, *approximate* where weights blend (the map
stretches). ``SkinStore.lip`` bounds how much it can overestimate (the stretch of the inverse map over the surface
band; the 1 % most squeezed points of a tight crease are left out), and the recipe's ``lipschitz`` reports it,
so sphere tracers step safely and readers can flag the part as approximate distance. Where two rest points land
on the same posed point (a fold inside a tight bend) the nearer surface wins, as a union.

Weights live in a ``WeightGrid``: at most ``K`` (bone, weight) pairs per cell of a regular grid over the soft parts'
rest bounds, sampled trilinearly. Cells outside the volume hold the weights of the nearest inside cell, so the map
is defined in the air around the surface too. Stores live in ``STORES`` under a content id (pose included) and are
held weakly, like band stores: a field model that uses one holds it.

``deform`` is the forward map (rest points and normals to posed ones): what the renderer's shell maps (FR9) pose
their rest sheet with.
"""

from __future__ import annotations

import hashlib
import weakref

import numpy as np

K = 4  # influences per cell (the 4-influence limit)
MODES = ("lbs", "dq")
NEWTON = 8  # Newton steps per candidate
CHUNK = 32768  # points per inverse batch
TABLE_MAX = 16_000_000  # a grid with at most this many (cell, bone) weights keeps a dense table for lookups
LIP_CAP = 8.0  # a map squeezed past this (a fold) is reported at this bound and as folded
STORES: weakref.WeakValueDictionary[str, SkinStore] = weakref.WeakValueDictionary()
GRIDS: weakref.WeakValueDictionary[str, WeightGrid] = weakref.WeakValueDictionary()


class SkinError(ValueError):
    """A skin store or weight grid that can't be used as given."""


# -- weights --------------------------------------------------------------------------------------------------------
class WeightGrid:
    """At most ``K`` (bone index, weight) pairs per cell. ``origin``: the centre of cell (0, 0, 0); ``cell``: its
    size; ``idx`` (nx, ny, nz, K) int16 (-1 = none) and ``w`` (nx, ny, nz, K) float32. ``band`` (m, 3): rest points
    near the surface (bounds of the posed shape, the stretch estimate).

    Parts: ``label`` (nx, ny, nz) int16 says which part each cell belongs to (-1: a blend between parts, any part
    may read it) and ``joined`` (parts, parts) which parts really meet. A part reads only cells of parts it meets,
    so a lookup near a gap thinner than a cell never mixes in the part across it, and ``part_bones`` (parts, bones)
    lists the only bones a part may follow at all. ``band_label``: each band point's part."""

    def __init__(self, origin, cell: float, idx: np.ndarray, w: np.ndarray, bones: list[str], band=None,
                 label=None, joined=None, band_label=None, part_bones=None):  # fmt: skip
        self.origin = np.asarray(origin, np.float64).reshape(3)
        self.cell = float(cell)
        if not self.cell > 0:
            raise SkinError("weight grid cell must be positive")
        self.idx = np.ascontiguousarray(idx, np.int16)
        self.w = np.ascontiguousarray(w, np.float32)
        if self.idx.ndim != 4 or self.idx.shape != self.w.shape or self.idx.shape[3] > K:
            raise SkinError(f"weight grid arrays must be (nx, ny, nz, <= {K}) and match")
        self.bones = list(bones)
        if self.idx.max(initial=-1) >= len(self.bones):
            raise SkinError("weight grid names a bone past its bone list")
        self.shape = np.asarray(self.idx.shape[:3], np.int64)
        self.band = np.zeros((0, 3)) if band is None else np.asarray(band, np.float64).reshape(-1, 3)
        self.label = None if label is None else np.ascontiguousarray(label, np.int16)
        if self.label is not None and self.label.shape != self.idx.shape[:3]:
            raise SkinError("weight grid labels must be one per cell")
        self.joined = None if joined is None else np.asarray(joined, bool)
        self.part_bones = None if part_bones is None else np.asarray(part_bones, bool)
        self.band_label = (np.full(len(self.band), -1, np.int16) if band_label is None
                           else np.asarray(band_label, np.int16).reshape(-1))  # fmt: skip
        h = hashlib.sha1()
        for a in (self.origin, np.float64(self.cell), self.idx, self.w, self.band, self.band_label,
                  np.zeros(0) if self.label is None else self.label,
                  np.zeros(0) if self.joined is None else self.joined,
                  np.zeros(0) if self.part_bones is None else self.part_bones):  # fmt: skip
            h.update(np.ascontiguousarray(a).tobytes())
        h.update("|".join(self.bones).encode())
        self.id = "wg-" + h.hexdigest()[:20]
        GRIDS[self.id] = self

    def nbytes(self) -> int:
        return int(self.idx.nbytes + self.w.nbytes + self.band.nbytes)

    def _table(self) -> np.ndarray | None:
        """(cells, bones) float32 weights, made once when it fits in TABLE_MAX floats (lookups then gather rows
        instead of scattering pairs); None for a grid too big for it."""
        if not hasattr(self, "_dense"):
            n, nb = int(np.prod(self.shape)), len(self.bones)
            self._dense = None
            if n * nb <= TABLE_MAX:
                t = np.zeros((n, nb), np.float32)
                bi = self.idx.reshape(n, -1)
                bw = self.w.reshape(n, -1)
                rows = np.arange(n)
                for k in range(bi.shape[1]):
                    ok = bi[:, k] >= 0
                    t[rows[ok], bi[ok, k]] += bw[ok, k]
                self._dense = t
        return self._dense

    def reads(self, part: int) -> np.ndarray | None:
        """(parts + 1,) which cell labels part ``part`` reads (the last entry: blend cells, label -1); None = all."""
        if part < 0 or self.label is None or self.joined is None:
            return None
        return np.append(self.joined[part], True)

    def dense(self, q: np.ndarray, part: int = -1) -> np.ndarray:
        """(n, bones) weights at rest points ``q``, trilinear between cells (clamped at the grid's edge). ``part``:
        read only cells of parts it meets (see the class); a point with no such corner reads them all."""
        q = np.asarray(q, np.float64).reshape(-1, 3)
        n, nb = len(q), len(self.bones)
        out = np.zeros((n, nb), np.float64)
        if n == 0 or nb == 0:
            return out
        g = (q - self.origin) / self.cell
        hi = self.shape - 1
        g = np.clip(g, 0.0, hi.astype(np.float64))
        i0 = np.minimum(np.floor(g).astype(np.int64), np.maximum(hi - 1, 0))
        f = g - i0
        rows = np.arange(n)
        ok_lab = self.reads(part)
        corners = []
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    ii = np.minimum(i0 + (dx, dy, dz), hi)
                    tw = (
                        (f[:, 0] if dx else 1 - f[:, 0])
                        * (f[:, 1] if dy else 1 - f[:, 1])
                        * (f[:, 2] if dz else 1 - f[:, 2])
                    )
                    corners.append((ii, tw))
        if ok_lab is not None:
            mask = [ok_lab[self.label[ii[:, 0], ii[:, 1], ii[:, 2]]] for ii, _ in corners]  # -1 reads the last
            tot = sum(tw * m for (_, tw), m in zip(corners, mask, strict=True))
            lost = tot < 1e-9  # no corner of its own: read them all
            corners = [(ii, np.where(lost, tw, tw * m)) for (ii, tw), m in zip(corners, mask, strict=True)]
        table = self._table()
        sy, sz = int(self.shape[1] * self.shape[2]), int(self.shape[2])
        for ii, tw in corners:
            if table is not None:
                out += tw[:, None] * table[ii[:, 0] * sy + ii[:, 1] * sz + ii[:, 2]]
                continue
            bi = self.idx[ii[:, 0], ii[:, 1], ii[:, 2]]
            bw = self.w[ii[:, 0], ii[:, 1], ii[:, 2]]
            for k in range(bi.shape[1]):  # each row once per (corner, k): plain fancy += is exact here
                ok = bi[:, k] >= 0
                out[rows[ok], bi[ok, k]] += tw[ok] * bw[ok, k]
        if part >= 0 and self.part_bones is not None:
            out[:, ~self.part_bones[part]] = 0.0
        s = out.sum(1, keepdims=True)
        return np.divide(out, s, out=np.zeros_like(out), where=s > 1e-12)


# -- bone motions ----------------------------------------------------------------------------------------------------
def _quat(R: np.ndarray) -> np.ndarray:
    """Unit quaternion (w, x, y, z) of rotation matrices (n, 3, 3)."""
    R = np.asarray(R, np.float64).reshape(-1, 3, 3)
    out = np.zeros((len(R), 4))
    for i, m in enumerate(R):
        tr = np.trace(m)
        if tr > 0:
            s = 2.0 * np.sqrt(tr + 1.0)
            out[i] = (0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s)
        else:
            j = int(np.argmax(np.diag(m)))
            a, b, c = j, (j + 1) % 3, (j + 2) % 3
            s = 2.0 * np.sqrt(max(1.0 + m[a, a] - m[b, b] - m[c, c], 1e-300))
            q = np.zeros(4)
            q[0] = (m[c, b] - m[b, c]) / s
            q[1 + a] = 0.25 * s
            q[1 + b] = (m[b, a] + m[a, b]) / s
            q[1 + c] = (m[c, a] + m[a, c]) / s
            out[i] = q
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)  # fmt: skip


def _qmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)],
                    -2)  # fmt: skip


class SkinStore:
    """A weight grid and one pose: ``M`` (bones, 3, 4) rest -> posed per bone, in the frame the skin node lives in
    (``offset``: that frame's origin in the grid's frame, so a point ``x`` there is ``x + offset`` on the grid).
    ``mode``: "lbs" or "dq". ``part``: the grid's part label this store bends (it reads only parts it meets)."""

    def __init__(self, grid: WeightGrid, M, mode: str = "lbs", offset=(0.0, 0.0, 0.0), part: int = -1):
        if mode not in MODES:
            raise SkinError(f"deform must be one of {', '.join(MODES)}")
        self.grid = grid
        self.mode = mode
        self.offset = np.asarray(offset, np.float64).reshape(3)
        self.part = int(part)
        M = np.asarray(M, np.float64).reshape(-1, 3, 4)
        if len(M) != len(grid.bones):
            raise SkinError(f"{len(M)} bone transforms for {len(grid.bones)} bones")
        # the grid's own frame: x_grid = x_local + offset, so a bone's map there is the same rotation and
        # t' = R off + t - off in the local frame
        self.M_grid = M
        loc = M.copy()
        loc[:, :, 3] = np.einsum("bij,j->bi", M[:, :, :3], self.offset) + M[:, :, 3] - self.offset
        self.M = loc
        self.Rinv = np.transpose(loc[:, :, :3], (0, 2, 1))
        if mode == "dq":
            self._q = _quat(loc[:, :, :3])
            tq = np.concatenate([np.zeros((len(loc), 1)), loc[:, :, 3]], 1)
            self._d = 0.5 * _qmul(tq, self._q)
        h = hashlib.sha1(grid.id.encode())
        h.update(np.ascontiguousarray(M).tobytes())
        h.update(self.offset.tobytes())
        h.update(f"{mode}|{self.part}".encode())
        self.id = "skin-" + h.hexdigest()[:20]
        self.lip, self.folded = self._stretch()
        self.lo, self.hi = self._bounds()
        STORES[self.id] = self

    # -- the forward map ----------------------------------------------------------------------------------------
    def weights(self, q: np.ndarray) -> np.ndarray:
        return self.grid.dense(np.asarray(q, np.float64).reshape(-1, 3) + self.offset, self.part)

    def blended(self, q: np.ndarray, W: np.ndarray | None = None) -> np.ndarray:
        """(n, 3, 4) the blended rest -> posed map at rest points ``q`` (local frame)."""
        W = self.weights(q) if W is None else W
        if self.mode == "lbs":
            A = np.einsum("nb,bij->nij", W, self.M)
            free = W.sum(1) < 1e-12  # no weight at all (a grid with no bones near): stays put
            A[free] = np.eye(3, 4)
            return A
        piv = np.argmax(W, axis=1)
        sign = np.sign(self._q @ self._q.T)[piv]  # (n, bones): align every quaternion with the point's main bone
        sign[sign == 0] = 1.0
        Ws = W * sign
        qr = Ws @ self._q
        qd = Ws @ self._d
        ln = np.linalg.norm(qr, axis=1, keepdims=True)
        free = ln[:, 0] < 1e-12
        ln[free] = 1.0
        qr, qd = qr / ln, qd / ln
        qr[free] = (1.0, 0.0, 0.0, 0.0)
        qd[free] = 0.0
        R = _qmat(qr)
        conj = qr * np.array([1.0, -1.0, -1.0, -1.0])
        t = 2.0 * _qmul(qd, conj)[:, 1:]
        return np.concatenate([R, t[:, :, None]], 2)

    def deform(self, q: np.ndarray, normals: np.ndarray | None = None):
        """Rest points (and unit normals) to posed ones, in the skin's frame. Normals go by the inverse transpose
        of the blended map, renormalised."""
        q = np.asarray(q, np.float64).reshape(-1, 3)
        A = self.blended(q)
        p = np.einsum("nij,nj->ni", A[:, :, :3], q) + A[:, :, 3]
        if normals is None:
            return p
        n = np.einsum("nji,nj->ni", np.linalg.inv(A[:, :, :3]), np.asarray(normals, np.float64).reshape(-1, 3))
        return p, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-18)

    # -- the inverse map --------------------------------------------------------------------------------------
    def inverse(self, p: np.ndarray, tol: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Rest points of posed points ``p``: (point indices, rest points), every converged rest point of each
        posed point (usually one; two in a fold). Points no candidate reaches are left out."""
        p = np.asarray(p, np.float64).reshape(-1, 3)
        tol = 0.02 * self.grid.cell if tol is None else float(tol)
        out_i, out_q = [], []
        for s in range(0, len(p), CHUNK):
            ii, q, res = self._newton(p[s : s + CHUNK], tol)
            ok = res < tol
            # the same rest point reached from two bones counts once
            ii, q = ii[ok], q[ok]
            if len(ii):
                key = np.concatenate([ii[:, None], np.round(q / (4 * tol)).astype(np.int64)], 1)
                _, first = np.unique(key, axis=0, return_index=True)
                ii, q = ii[first], q[first]
            out_i.append(ii + s)
            out_q.append(q)
        if not out_i:
            return np.zeros(0, np.int64), np.zeros((0, 3))
        return np.concatenate(out_i), np.concatenate(out_q)

    def closest(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For posed points the inverse can't reach: each one's best rest point and how far its image lands from
        it (inf where no bone could hold it)."""
        p = np.asarray(p, np.float64).reshape(-1, 3)
        q_out = np.zeros_like(p)
        r_out = np.full(len(p), np.inf)
        ii, q, res = self._newton(p, 0.02 * self.grid.cell)
        if len(ii):
            order = np.lexsort((res, ii))
            first = order[np.r_[True, ii[order][1:] != ii[order][:-1]]]
            q_out[ii[first]], r_out[ii[first]] = q[first], res[first]
        return q_out, r_out

    def _newton(self, P: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Newton from each candidate bone's rigid inverse: (point index, rest point, residual) per candidate."""
        near = self._candidates(P)  # a candidate per bone that could hold the point
        ii, bb = np.nonzero(near)
        if len(ii) == 0:
            return ii, np.zeros((0, 3)), np.zeros(0)
        q = np.einsum("nij,nj->ni", self.Rinv[bb], P[ii] - self.M[bb, :, 3])
        target = P[ii]
        res = np.full(len(q), np.inf)
        live = np.arange(len(q))
        for _ in range(NEWTON + 1):  # Newton steps on the candidates not there yet
            A = self.blended(q[live])
            r = target[live] - (np.einsum("nij,nj->ni", A[:, :, :3], q[live]) + A[:, :, 3])
            res[live] = np.linalg.norm(r, axis=1)
            keep = res[live] >= 1e-4 * tol  # Newton is quadratic: a step more is cheap
            live, A, r = live[keep], A[keep], r[keep]
            if not len(live) or _ == NEWTON:
                break
            try:
                step = np.linalg.solve(A[:, :, :3], r[:, :, None])[:, :, 0]
            except np.linalg.LinAlgError:
                step = r
            q[live] = q[live] + step
        return ii, q, res

    def _candidates(self, P: np.ndarray) -> np.ndarray:
        """(n, bones) which bones could have moved each posed point there: inside that bone's posed reach."""
        lo, hi = self._reach
        out = np.zeros((len(P), len(lo)), bool)
        near = np.nonzero(np.all((P >= self.lo) & (P <= self.hi), axis=1))[0]  # most points: nowhere near
        if len(near):
            Q = P[near]
            for b in range(len(lo)):
                if lo[b, 0] <= hi[b, 0]:
                    out[near, b] = np.all((Q >= lo[b]) & (Q <= hi[b]), axis=1)
        return out

    # -- derived numbers ----------------------------------------------------------------------------------------
    def _band(self) -> np.ndarray:
        """The grid's band points around this store's own part (all of them for a store with no part), in its
        frame."""
        g = self.grid
        band = g.band if self.part < 0 or g.label is None else g.band[g.band_label == self.part]
        return band - self.offset

    def _stretch(self) -> tuple[float, bool]:
        """Upper bound on how much the carried distance can overestimate: the largest |J^-1| of the forward map over
        the surface band (finite differences), with a margin."""
        band = self._band()
        if len(band) == 0:
            return 1.0, False
        if np.allclose(self.M, np.eye(3, 4)[None]):
            return 1.0, False
        e = 0.25 * self.grid.cell
        J = np.zeros((len(band), 3, 3))
        for a in range(3):
            d = np.zeros(3)
            d[a] = e
            J[:, :, a] = (self.deform(band + d) - self.deform(band - d)) / (2 * e)
        smin = np.linalg.svd(J, compute_uv=False)[:, -1]
        # a tight bend's inner crease squeezes a few points flat whatever the weights (linear blend's collapse):
        # those are left out of the bound (99th percentile), and the part is folded when more than 1 % are
        folded = bool(np.mean(smin < 1.0 / LIP_CAP) > 0.01)
        s = float(np.quantile(smin, 0.01))
        return float(min(LIP_CAP, max(1.0, 1.1 / max(s, 1e-9)))), folded

    def _bounds(self) -> tuple[np.ndarray, np.ndarray]:
        g = self.grid
        band = self._band()
        nb = len(self.M)
        pad = 2.0 * g.cell
        # each bone's posed reach: the band points it weighs, moved by the blend; a candidate test box
        if len(band):
            W = self.weights(band)
            P = self.deform(band)
            lo = np.full((nb, 3), np.inf)
            hi = np.full((nb, 3), -np.inf)
            for b in range(nb):
                m = W[:, b] > 1e-4
                if m.any():
                    lo[b], hi[b] = P[m].min(0) - pad, P[m].max(0) + pad
            self._reach = (lo, hi)
            return P.min(0) - pad, P.max(0) + pad
        lo0 = g.origin - self.offset
        hi0 = lo0 + (g.shape - 1) * g.cell
        c = np.array([[x, y, z] for x in (lo0[0], hi0[0]) for y in (lo0[1], hi0[1]) for z in (lo0[2], hi0[2])])
        P = np.concatenate([np.einsum("bij,nj->bni", self.M[:, :, :3], c) + self.M[:, None, :, 3]]).reshape(-1, 3)
        self._reach = (np.repeat(P.min(0)[None], nb, 0), np.repeat(P.max(0)[None], nb, 0))
        return P.min(0) - pad, P.max(0) + pad

    def box_distance(self, p: np.ndarray) -> np.ndarray:
        """Distance to the posed bounds (0 inside): a lower bound on the distance to the surface, for points no
        candidate reaches."""
        p = np.asarray(p, np.float64).reshape(-1, 3)
        return np.linalg.norm(np.maximum(np.maximum(self.lo - p, p - self.hi), 0.0), axis=1)


def get(sid: str) -> SkinStore:
    s = STORES.get(sid)
    if s is None:
        raise SkinError(f"no skin store {sid!r} in memory (a posed field outlived its pose)")
    return s
