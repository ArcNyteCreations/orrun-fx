# SPDX-License-Identifier: GPL-3.0-or-later
"""Soft weights (hands-on R2b): how much each bone moves each point of a rig's soft parts.

Hard parts ride one bone whole (R2a). A soft part (``rig["skin"]["parts"]``: a tentacle, a rubber boot over a knee)
bends, so every point of it has weights: at most four bones, summing to 1.

**Volume weights are the starting guess.** The soft parts are sampled on a grid. Each bone's distance to every
cell is measured *through the inside of the parts* (shortest paths between neighbouring inside cells, from the
cells the bone passes through), never across the air. Two parts only connect where they really meet: where they
overlap, or where a blend fills the room between them. A gap between them, however thin, cuts every path, so a
finger never pulls its neighbour and the left boot never follows the right knee. A cell's guess is the inverse
fourth power of each bone's inner distance, normalised. A base mesh's weights can be the guess instead
(``transfer``), still kept to the bones that reach the cell through the volume; cells far from the base
mesh (``TRANSFER_REACH`` cells) keep the volume guess.

**Then the strokes,** in order, like an Edit node's op list (``strokes``): ``add``, ``subtract`` and ``replace``
dabs with a smooth falloff, ``blur`` (a dab that averages each cell with its inner neighbours), ``smooth`` (the
whole map), ``gradient`` (a ramp from one point to another), ``mirror`` (one side of x = 0 copied to the other with
``.L``/``.R`` bones swapped) and ``normalize``. After every stroke the weights are normalised again (auto-normalise):
a bone painted up takes its share from the others. Locked bones (``locks``) are never changed, by a stroke or by
normalising. Last, each cell keeps its ``limit`` strongest bones (4 by default) and is normalised once more.

The map is drawn as a luminance ramp with iso-contours at 0.25, 0.5 and 0.75 (``ramp``, ``contour``), so it reads
in greyscale; ``probe`` answers the numbers at a point.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from ..fields import features as F
from ..fields.model import FieldModel
from . import spec as S

CELLS = 48  # grid cells along the soft parts' longest side
MAX_CELLS = 3_000_000
POWER = 4.0  # inverse power of the inner distance in the volume guess
FLOOR = 0.01  # weights under this are dropped before the influence limit
LEVELS = (0.25, 0.5, 0.75)  # iso-contours of the drawn map
AIR = 3.0  # air cells within this many cells of the surface get smoothed weights (``Weights._air``)
AIR_PASSES = 6
TRANSFER_REACH = 3.0  # cells farther than this many cells from every base mesh point keep the volume guess
# 13 of the 26 neighbours: the other 13 are the same edges seen from the far cell
_HALF = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) > (0, 0, 0)]


def settings(rig: dict) -> dict:
    """The rig's skin settings with defaults (``{}`` when it has no soft parts)."""
    sk = rig.get("skin") or {}
    return {
        "parts": list(sk.get("parts", [])),
        "deform": sk.get("deform", "lbs"),
        "cells": int(sk.get("cells", CELLS)),
        "limit": int(sk.get("limit", 4)),
        "locks": list(sk.get("locks", [])),
        "strokes": list(sk.get("strokes", [])),
        "transfer": sk.get("transfer"),
    }


def soft_parts(rig: dict) -> list[str]:
    return list((rig.get("skin") or {}).get("parts", []))


def key(rig: dict) -> str:
    """What the weights depend on in the rig (bones and skin settings, not joint limits or poses)."""
    bones = S.bones(rig)
    sk = dict(settings(rig))
    sk.pop("deform")
    return hashlib.sha1(json.dumps([list(bones), bones, sk], sort_keys=True, default=float).encode()).hexdigest()


def _seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-18), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def _falloff(t: np.ndarray, hardness: float) -> np.ndarray:
    from splatchar.paint.brush import falloff

    return falloff(t, hardness)


class Weights:
    """The weights of one rig's soft parts on one rest field. ``grid``: the ``splatchar.model.skin.WeightGrid``
    the posed field reads; ``centres`` (n, 3) the inside cells and ``W`` (n, bones) their weights."""

    def __init__(self, f: FieldModel, rig: dict):
        from scipy import ndimage
        from splatchar.model.skin import WeightGrid

        st = settings(rig)
        bk = _base_key(f, rig)
        base = _BASES.get(bk)
        if base is None:
            self._base(f, rig, st)
            base = {k: v for k, v in self.__dict__.items() if k != "_lookup"}
            _BASES[bk] = base
            while len(_BASES) > 4:
                _BASES.pop(next(iter(_BASES)))
        else:
            _BASES[bk] = _BASES.pop(bk)  # most recent last
            self.__dict__.update(base)
        self._guess = base["W"]  # the volume guess (and transfer), shared: never written
        self.W = base["W"].copy()
        self.locks = [b for b in st["locks"] if b in self.bones]
        for i, stroke in enumerate(st["strokes"]):
            try:
                self._stroke(stroke)
            except (KeyError, TypeError, ValueError) as e:
                raise S.RigError(f"weight stroke {i + 1} ({stroke.get('op', '?')}): {e}") from None
        self.W = self._limit(self.W, int(st["limit"]))
        self.unweighted = int(np.count_nonzero(self.W.sum(1) < 1e-6))  # after the strokes, not the guess's

        # -- the grid the posed field reads -------------------------------------------------------------------------
        shape, inside, cid, g = self.shape, self._inside, self._cid, self._g
        _, ind = ndimage.distance_transform_edt(~inside.reshape(tuple(shape)), return_indices=True)
        nearest = np.ravel_multi_index(tuple(ind.reshape(3, -1)), tuple(shape))
        full = cid[nearest]
        Wf = self._air(self.W[full], full)  # (cells, bones)
        kk = min(4, len(self.bones))
        top = np.argsort(-Wf, axis=1)[:, :kk]
        tw = np.take_along_axis(Wf, top, 1)
        top[tw <= 0] = -1
        tw[tw <= 0] = 0
        tw = _norm(tw)  # the air's smoothed weights may have spread past four bones
        label = self._part_of[full]
        bi = np.nonzero(np.abs(self._d_soft) < 1.5 * self.h)[0]
        if len(bi) > 6000:  # thinned, but every part keeps its extreme cells (the posed bounds need its tips)
            keep = [bi[np.linspace(0, len(bi) - 1, 6000).astype(int)]]
            lab, cen = label[bi], g[bi]
            for k in np.unique(lab):
                m = np.nonzero(lab == k)[0]
                keep.append(bi[m[np.argmin(cen[m], 0)]])
                keep.append(bi[m[np.argmax(cen[m], 0)]])
            bi = np.unique(np.concatenate(keep))
        # the bones each part may follow: those weighing any cell of a part it meets (or of a blend it touches)
        pb = np.zeros((len(self.adding), len(self.bones)), bool)
        has = self.W > 0
        for k in range(len(self.adding)):
            rows = np.append(self.joined[k], True)[self._part_of] if len(self._part_of) else np.zeros(0, bool)
            pb[k] = has[rows].any(0)
        self.grid = WeightGrid(self.origin, self.h, top.reshape(*shape, kk), tw.reshape(*shape, kk), self.bones,
                               g[bi], label.reshape(tuple(shape)), self.joined, label[bi], pb)  # fmt: skip

    def _air(self, Wf: np.ndarray, full: np.ndarray) -> np.ndarray:
        """Weights in the air around the parts: each air cell starts with its nearest inside cell's and is then
        averaged with its air neighbours of the same part (inside cells fixed), so the map has no steps where two
        inside cells' nearest regions meet (a step there would fold the posed field)."""
        shape = tuple(self.shape)
        lab = self._part_of[full].reshape(shape)
        inside = self._inside.reshape(shape)
        Wg = Wf.reshape(*shape, -1).copy()
        air = ~inside & (np.abs(self._d_soft.reshape(shape)) < AIR * self.h)
        if not air.any():
            return Wf
        for _ in range(AIR_PASSES):
            acc = np.zeros_like(Wg)
            cnt = np.zeros(shape)
            for ax in range(3):
                for sgn in (1, -1):
                    nb = np.roll(Wg, sgn, axis=ax)
                    same = np.roll(lab, sgn, axis=ax) == lab
                    edge: list[slice | int] = [slice(None)] * 3
                    edge[ax] = 0 if sgn == 1 else -1
                    same[tuple(edge)] = False  # no wrap-around
                    acc += nb * same[..., None]
                    cnt += same
            mean = np.divide(acc, cnt[..., None], out=Wg.copy(), where=cnt[..., None] > 0)
            Wg[air] = mean[air]
        return _norm(Wg.reshape(Wf.shape))

    def part_label(self, part: str) -> int:
        """The grid label of soft part ``part`` (-1 for a soft cutter: it reads every cell)."""
        return self.adding.index(part) if part in self.adding else -1

    def _base(self, f: FieldModel, rig: dict, st: dict) -> None:
        """Everything before the strokes: the grid, the inner graph and the volume (or transferred) guess."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra

        self.parts = st["parts"]
        if not self.parts:
            raise S.RigError("no soft parts: mark parts soft first (Shift+click in Weights, or rig_soft)")
        bones = S.bones(rig)
        if not bones:
            raise S.RigError("no bones to weight the soft parts to: lay bones first (E in Rig mode, or rig_bone)")
        self.bones = list(bones)
        nb = len(self.bones)
        r = f.recipe()
        ids = r.shape_ids()
        soft_ix = set()
        adding, offs = [], []
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for s in self.parts:
            try:
                pol, off = F.placement(r, s)
            except F.FeatureError as e:
                raise S.RigError(f"soft part {s}: {e}") from None
            soft_ix.add(ids.index(s))
            if pol < 0:
                continue
            a, b = r._node_bounds(s)
            lo, hi = np.minimum(lo, np.asarray(a) + off), np.maximum(hi, np.asarray(b) + off)
            adding.append(s)
            offs.append(off)
        if not adding:
            raise S.RigError("the soft parts only cut: a soft part must add material")
        size = float((hi - lo).max())
        h = size / max(int(st["cells"]), 8)
        lo, hi = lo - 2.0 * h, hi + 2.0 * h
        shape = np.maximum(np.ceil((hi - lo) / h).astype(np.int64) + 1, 2)
        if int(np.prod(shape)) > MAX_CELLS:
            raise S.RigError(f"the weight grid would hold {int(np.prod(shape)):,} cells: lower cells (now {st['cells']})")
        self.h = h
        self.origin = lo
        self.shape = shape
        axes = [lo[i] + h * np.arange(shape[i]) for i in range(3)]
        g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        Dp = np.stack([r.evaluate(g - o, s)[0] for s, o in zip(adding, offs, strict=True)])  # (parts, cells)
        d_soft = Dp.min(0)
        cell_part = Dp.argmin(0)
        whole, own = r.evaluate(g)
        blend = (whole < 0) & np.isin(own, list(soft_ix)) & (d_soft >= 0)  # a blend's fill between soft parts
        inside = (d_soft < 0) | blend
        for k in range(len(adding)):  # a part thinner than a cell still gets its cells
            if not np.any((cell_part == k) & (Dp[k] < 0)):
                inside |= Dp[k] < 0.5 * h
        flat = np.nonzero(inside)[0]
        if len(flat) == 0:
            raise S.RigError("the soft parts are too thin for the weight grid: raise cells")
        self.centres = g[flat]
        n = len(flat)
        cid = np.full(len(g), -1, np.int64)
        cid[flat] = np.arange(n)
        part_of = cell_part[flat]
        # a blend's fill belongs to the part the field says owns it there (its edges to the next part count as
        # meeting, below)
        to_adding = np.full(len(ids), -1, np.int64)
        for k, s in enumerate(adding):
            to_adding[ids.index(s)] = k
        bl = blend[flat]
        oa = to_adding[own[flat][bl]]
        part_of[np.nonzero(bl)[0][oa >= 0]] = oa[oa >= 0]

        # -- the inner graph: neighbouring inside cells, two parts joined only where they really meet ----------
        ijk = np.stack(np.unravel_index(flat, tuple(shape)), 1)
        A, B, L = [], [], []
        joined = np.zeros((len(adding), len(adding)), bool)
        np.fill_diagonal(joined, True)
        cross = []
        for off in _HALF:
            o = np.asarray(off)
            j = ijk + o
            ok = np.all((j >= 0) & (j < shape), axis=1)
            nbr = np.full(n, -1, np.int64)
            nbr[ok] = cid[np.ravel_multi_index(tuple(j[ok].T), tuple(shape))]
            m = nbr >= 0
            a, b = np.nonzero(m)[0], nbr[m]
            A.append(a)
            B.append(b)
            L.append(np.full(len(a), h * float(np.linalg.norm(o))))
            pa, pb = part_of[a], part_of[b]
            x = (pa != pb) & (pa >= 0) & (pb >= 0)
            cross.append((a[x], b[x]))
        A, B, L = np.concatenate(A), np.concatenate(B), np.concatenate(L)
        ca = np.concatenate([c[0] for c in cross])
        cb = np.concatenate([c[1] for c in cross])
        if len(ca):
            mid = 0.5 * (self.centres[ca] + self.centres[cb])
            pa, pb = part_of[ca], part_of[cb]
            da = np.empty(len(ca))
            db = np.empty(len(ca))
            for k, (s, o) in enumerate(zip(adding, offs, strict=True)):
                ma, mb = pa == k, pb == k
                if ma.any():
                    da[ma] = r.evaluate(mid[ma] - o, s)[0]
                if mb.any():
                    db[mb] = r.evaluate(mid[mb] - o, s)[0]
            wm, om = r.evaluate(mid)
            meet = (np.maximum(da, db) < 0) | ((wm < 0) & np.isin(om, list(soft_ix)) & (np.minimum(da, db) > 0))
            joined[pa[meet], pb[meet]] = True
            joined[pb[meet], pa[meet]] = True
        # parts that overlap at a cell centre are joined too
        for k in range(len(adding)):
            for m2 in range(k + 1, len(adding)):
                if np.any((Dp[k] < 0) & (Dp[m2] < 0)):
                    joined[k, m2] = joined[m2, k] = True
        pa, pb = part_of[A], part_of[B]
        keep = (pa < 0) | (pb < 0) | joined[np.maximum(pa, 0), np.maximum(pb, 0)]
        A, B, L = A[keep], B[keep], L[keep]
        self.graph = coo_matrix((L, (A, B)), shape=(n, n)).tocsr()
        self.edges = (A, B)

        # -- the volume guess -------------------------------------------------------------------------------------
        G = np.full((n, nb), np.inf)
        for k, bname in enumerate(self.bones):
            bone = bones[bname]
            sd = _seg_dist(self.centres, np.asarray(bone["head"], np.float64), np.asarray(bone["tail"], np.float64))
            seeds = np.nonzero(sd < 0.87 * h)[0]
            if len(seeds) == 0:
                near = int(np.argmin(sd))
                if sd[near] > 1.5 * h:
                    continue  # the bone never passes through the soft parts: no weight here
                seeds = np.array([near])
            G[:, k] = dijkstra(self.graph, directed=False, indices=seeds, min_only=True) + sd[seeds].min()
        self.reach = np.isfinite(G)
        with np.errstate(divide="ignore"):
            W = np.where(self.reach, 1.0 / (G + 0.5 * h) ** POWER, 0.0)
        W = _norm(W)
        tr = st["transfer"]
        if tr:
            W = self._transfer(W, tr)
        self.W = W
        self.unweighted = int(np.sum(W.sum(1) < 1e-9))
        self._inside, self._cid, self._g, self._d_soft = inside, cid, g, d_soft
        self._part_of, self.joined, self.adding = part_of, joined, adding

    # -- the ops ---------------------------------------------------------------------------------------------
    def _bone(self, name) -> int:
        if name not in self.bones:
            raise ValueError(f"no bone {name!r}")
        return self.bones.index(name)

    def _renorm(self, W: np.ndarray, rows: np.ndarray, painted: int | None) -> None:
        """Auto-normalise rows of W in place: locked bones stay, the painted bone keeps its value (up to what the
        locks leave), the rest share what is left in proportion (or by the volume guess when all are 0)."""
        lk = [self._bone(b) for b in self.locks]
        free = np.ones(W.shape[1], bool)
        free[lk] = False
        sub = W[rows]
        room = np.clip(1.0 - sub[:, ~free].sum(1), 0.0, 1.0)
        if painted is not None and free[painted]:
            sub[:, painted] = np.minimum(sub[:, painted], room)
            room = room - sub[:, painted]
            free[painted] = False
        others = sub[:, free]
        s = others.sum(1, keepdims=True)
        empty = s[:, 0] < 1e-12
        if empty.any():  # nothing left to share it out by: the volume guess (closest bones first), else reach
            guess = self._guess[rows][:, free].astype(np.float64)
            none = guess.sum(1) < 1e-12
            guess[none] = self.reach[rows][none][:, free]
            others[empty] = guess[empty]
            s = others.sum(1, keepdims=True)
        others = np.divide(others, s, out=np.zeros_like(others), where=s > 1e-12) * room[:, None]
        sub[:, free] = others
        W[rows] = sub

    def _stroke(self, st: dict) -> None:
        op = st["op"]
        W = self.W
        if op in ("add", "subtract", "replace", "blur"):
            at = np.asarray(st["at"], np.float64)
            rad = float(st["radius"])
            t = np.linalg.norm(self.centres - at, axis=1) / rad
            rows = np.nonzero(t < 1.0)[0]
            if len(rows) == 0:
                return
            fall = float(st.get("strength", 1.0)) * _falloff(t[rows], float(st.get("hardness", 0.5)))
            if op == "blur":
                self._smooth(rows, fall)
                return
            b = self._bone(st["bone"])
            if st["bone"] in self.locks:
                return
            reach = self.reach[rows, b]
            fall = fall * reach  # a bone can't be painted where the volume doesn't reach it
            if op == "add":
                W[rows, b] = np.clip(W[rows, b] + fall, 0.0, 1.0)
            elif op == "subtract":
                W[rows, b] = np.clip(W[rows, b] - fall, 0.0, 1.0)
            else:
                v = float(st.get("value", 1.0))
                W[rows, b] = W[rows, b] + (v - W[rows, b]) * np.clip(fall, 0.0, 1.0)
            self._renorm(W, rows, b)
        elif op == "smooth":
            for _ in range(max(1, int(st.get("passes", 2)))):
                self._smooth(np.arange(len(W)), np.full(len(W), float(st.get("strength", 0.5))))
        elif op == "gradient":
            b = self._bone(st["bone"])
            if st["bone"] in self.locks:
                return
            a0, a1 = np.asarray(st["from"], np.float64), np.asarray(st["to"], np.float64)
            ax = a1 - a0
            ln = float(np.linalg.norm(ax))
            if ln < 1e-9:
                raise ValueError("a gradient needs two different points")
            rad = float(st.get("radius", ln))
            rows = np.nonzero(_seg_dist(self.centres, a0, a1) < rad)[0]
            t = np.clip(((self.centres[rows] - a0) @ ax) / (ln * ln), 0.0, 1.0)
            v0, v1 = float(st.get("value_from", 1.0)), float(st.get("value_to", 0.0))
            W[rows, b] = np.where(self.reach[rows, b], v0 + (v1 - v0) * t, 0.0)
            self._renorm(W, rows, b)
        elif op == "mirror":
            from .bones import mirror_name

            src = 1.0 if st.get("from", "+x") == "+x" else -1.0
            rows = np.nonzero(self.centres[:, 0] * src < -1e-9)[0]  # the side being written
            m = self.centres[rows] * np.array([-1.0, 1.0, 1.0])
            gi = np.clip(np.round((m - self.origin) / self.h).astype(np.int64), 0, self.shape - 1)
            srcrow = self._near_cell(np.ravel_multi_index(tuple(gi.T), tuple(self.shape)))
            perm = np.arange(len(self.bones))
            for i, bname in enumerate(self.bones):
                mb = mirror_name(bname)
                if mb in self.bones:
                    perm[i] = self.bones.index(mb)
            new = np.zeros((len(rows), len(self.bones)))
            new[:, perm] = W[srcrow]  # bone i's weight there is its mirror's here
            lk = [self._bone(x) for x in self.locks]
            new[:, lk] = W[rows][:, lk]
            new = np.where(self.reach[rows], new, 0.0)
            W[rows] = new
            self._renorm(W, rows, None)
        elif op == "normalize":
            self._renorm(W, np.arange(len(W)), None)
        else:
            raise ValueError(f"unknown op {op!r}; one of {', '.join(S.SKIN_OPS)}")

    def _near_cell(self, flat: np.ndarray) -> np.ndarray:
        # before the grid exists (during strokes) the nearest inside cell comes from a lookup built once
        if not hasattr(self, "_lookup"):
            from scipy.spatial import KDTree

            self._lookup = KDTree(self.centres)
        gp = self.origin + self.h * np.stack(np.unravel_index(flat, tuple(self.shape)), 1)
        return self._lookup.query(gp)[1]

    def _smooth(self, rows: np.ndarray, amount: np.ndarray) -> None:
        """Each cell in ``rows`` moves ``amount`` of the way to its inner neighbours' mean (locked bones stay)."""
        if getattr(self, "_nbr", None) is None:  # the symmetric neighbour graph, once per Weights
            G = self.graph
            Gs = (G + G.T).tocsr()
            Gs.data[:] = 1.0
            self._nbr = (Gs, np.asarray(Gs.sum(1)).ravel())
        Gs, deg = self._nbr
        d = deg[rows][:, None]
        mean = np.divide(Gs[rows] @ self.W, d, out=self.W[rows].copy(), where=d > 0)  # only the rows it touches
        lk = [self._bone(b) for b in self.locks]
        new = self.W[rows] + (mean - self.W[rows]) * np.clip(amount, 0.0, 1.0)[:, None]
        new[:, lk] = self.W[rows][:, lk]
        new = np.where(self.reach[rows], new, 0.0)
        self.W[rows] = new
        self._renorm(self.W, rows, None)

    def _transfer(self, W: np.ndarray, tr: dict) -> np.ndarray:
        from scipy.spatial import KDTree

        pts = np.asarray(tr["points"], np.float64).reshape(-1, 3)
        Wt = np.zeros_like(W)
        tree = KDTree(pts)
        k = min(4, len(pts))
        d, ix = tree.query(self.centres, k=k)
        d, ix = np.asarray(d).reshape(len(self.centres), k), np.asarray(ix).reshape(len(self.centres), k)
        iw = 1.0 / np.maximum(d, 1e-9) ** 2
        iw /= iw.sum(1, keepdims=True)
        for bname, vals in tr["weights"].items():
            if bname not in self.bones:
                continue
            v = np.asarray(vals, np.float64)
            if len(v) != len(pts):
                raise S.RigError(f"transfer: bone {bname} has {len(v)} weights for {len(pts)} points")
            Wt[:, self.bones.index(bname)] = (v[ix] * iw).sum(1)
        Wt = np.where(self.reach, Wt, 0.0)  # still only bones the volume reaches
        Wt = _norm(Wt)
        none = (Wt.sum(1) < 1e-9) | (d[:, 0] > TRANSFER_REACH * self.h)  # far from the base mesh: the volume's
        Wt[none] = W[none]
        return Wt

    def _limit(self, W: np.ndarray, limit: int) -> np.ndarray:
        W = np.where(W < FLOOR, 0.0, W)
        if W.shape[1] > limit:
            cut = np.argsort(-W, axis=1)[:, limit:]
            np.put_along_axis(W, cut, 0.0, axis=1)
        return _norm(W)

    # -- reading -----------------------------------------------------------------------------------------------
    def probe(self, point) -> dict[str, float]:
        """The weights at a rest point: ``{bone: weight}``, strongest first, zeros left out."""
        w = self.grid.dense(np.asarray(point, np.float64).reshape(1, 3))[0]
        order = np.argsort(-w)
        return {self.bones[i]: round(float(w[i]), 4) for i in order if w[i] > 1e-4}

    def surface(self, f: FieldModel, count: int = 1500) -> tuple[np.ndarray, np.ndarray]:
        """Up to ``count`` rest points on the soft parts' surface and their weights (count, bones)."""
        flat = np.nonzero(np.abs(self._d_soft) < 0.75 * self.h)[0]
        if len(flat) > count:
            flat = flat[np.linspace(0, len(flat) - 1, count).astype(int)]
        p = self.origin + self.h * np.stack(np.unravel_index(flat, tuple(self.shape)), 1)
        for _ in range(3):  # onto the surface along the field's gradient
            p = p - f.distance(p)[:, None] * f.gradient(p)
        return p, self.grid.dense(p)

    def nbytes(self) -> int:
        return self.grid.nbytes()


def _norm(W: np.ndarray) -> np.ndarray:
    s = W.sum(1, keepdims=True)
    return np.divide(W, s, out=np.zeros_like(W), where=s > 1e-12)


_BASES: dict[tuple, dict] = {}  # the last few volume guesses, so a stroke doesn't redo the inner distances


def _base_key(f: FieldModel, rig: dict) -> tuple:
    bones = S.bones(rig)
    st = settings(rig)
    sk = {k: st[k] for k in ("parts", "cells", "transfer")}
    return (f.key(), hashlib.sha1(json.dumps([list(bones), bones, sk], sort_keys=True, default=float).encode()).hexdigest())


_WEIGHTS: dict = {}  # (field key, rig key) -> Weights, the few most recent (each paint drag makes a new key)


def weights(f: FieldModel, rig: dict) -> Weights:
    """The rig's weights on rest field ``f``: a small LRU (the last few strokes, for undo), so painting doesn't grow
    memory with every drag."""
    k = (f.key(), key(rig))
    wt = _WEIGHTS.pop(k, None)
    if wt is None:
        wt = Weights(f, rig)
    _WEIGHTS[k] = wt  # most recent last
    while len(_WEIGHTS) > 4:
        _WEIGHTS.pop(next(iter(_WEIGHTS)))
    return wt


# -- drawing the map ------------------------------------------------------------------------------------------------
def ramp(w) -> np.ndarray:
    """(n, 3) sRGB 0..1 for weights 0..1: a pure luminance ramp (near-black to near-white), so it reads the same in
    greyscale and to every colour vision."""
    w = np.clip(np.asarray(w, np.float64), 0.0, 1.0)
    L = 0.06 + 0.88 * w  # sRGB level; luminance rises with it everywhere
    return np.repeat(L[..., None], 3, -1)


def contour(w, width: float = 0.03, levels=LEVELS) -> np.ndarray:
    """(n,) the iso-contour each weight lies on (index into ``levels``), or -1. A contour is drawn in the ramp's
    opposite end (dark on light, light on dark) so it stands out in greyscale too."""
    w = np.asarray(w, np.float64)
    out = np.full(w.shape, -1, np.int64)
    for i, lv in enumerate(levels):
        out[np.abs(w - lv) < width] = i
    return out


def contour_ink(w) -> np.ndarray:
    """(n, 3) the contour's own grey: dark over the light half of the ramp, light over the dark half."""
    w = np.asarray(w, np.float64)
    L = np.where(w >= 0.5, 0.02, 0.98)
    return np.repeat(L[..., None], 3, -1)


def luminance(rgb) -> np.ndarray:
    """Relative luminance (WCAG) of sRGB 0..1 colours."""
    c = np.asarray(rgb, np.float64)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return lin @ np.array([0.2126, 0.7152, 0.0722])
