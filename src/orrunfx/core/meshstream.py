# SPDX-License-Identifier: GPL-3.0-or-later
"""Streamed level of detail for huge meshes (docs/NATIVE_CORE.md "Streamed meshes").

``build(geo)`` makes a ``MeshLOD`` out of core, the way core/stream.py does for points: the source (points,
polygons, maybe spilled to disk, core/spill.py) is read span by span and never whole.

1. **Triangles by index.** ``Tris`` numbers the fan triangles of every closed polygon (like
   ``Geometry.triangles``) and makes any span of them from the polygon arrays on demand.
2. **Buckets.** The triangles' centres are grouped into compact buckets (``stream.group``: Morton histogram,
   counting sort, crowded buckets regrouped), so a bucket's triangles and their corners are a small region.
3. **Per bucket**, the triangles sorted in Z-order of their centres and cut into chunks of CHUNK (16,384) triangles.
   Coarser levels come from **vertex clustering** on the octree of the whole mesh's bounding cube: at depth d every
   corner moves to the mean of the bucket's corners in its cell, triangles whose corners share a cell vanish,
   and repeats inside a chunk are dropped. A level is kept when it at least halves the triangles, down to none.
   A chunk's error at a level is the farthest any of its corners moved, so the surface drawn is never further
   off than that; ``select`` then works exactly as for points (``PointLOD.select``: per chunk, the coarsest level
   under ``max_error_px``, budget by triangles).
4. Levels are written in chunk order to raw files (``L<l>.T.f32``: three corners per triangle), padded to LEVELS
   by repeating a bucket's coarsest level. ``meta.json`` (format ``orrunfx.meshstream/1``) is written last.

Cells are shared by all buckets, so a cell split between two buckets has a corner position per bucket: a seam
can open by at most the error of the levels on either side, which ``select`` keeps under a pixel. Level 0 is
the triangles as they are. ``view(geo)`` builds in the background and keeps the result in the LOD cache like
stream.view. Nothing here imports Qt.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import native, rows, spill, stream
from .lod import PointLOD, Selection

FORMAT = "orrunfx.meshstream/1"
LEVELS = stream.LEVELS
DEPTH = 21  # Morton bits per axis
BYTES_PER_TRI = 400  # measured peak RAM of one bucket's build per triangle
CHUNK = 16_384  # triangles per chunk: finer than points' 65,536, so a camera close to a big surface spends its
# budget near itself (a chunk's error is judged from its nearest point)


# -- triangles by index ------------------------------------------------------------------------------------
class Tris:
    """The fan triangles of a mesh's closed polygons of 3+ corners, numbered polygon by polygon: ``tris[a:b]``
    or ``tris[ids]`` gives their corner point indices (m, 3) int64 without making the others."""

    def __init__(self, prim_start, vertex_point, prim_closed):
        self.prim_start, self.vertex_point, self.prim_closed = prim_start, vertex_point, prim_closed
        n_prims = len(prim_start) - 1
        self.tri_start = spill.empty(n_prims + 1, np.int64) if n_prims >= 0 else np.zeros(1, np.int64)
        self.tri_start[0] = 0
        running = 0
        for a, b in rows.spans(n_prims):  # a running sum: one pass, span by span
            sz = np.diff(np.asarray(prim_start[a:b + 1], np.int64))
            k = np.where(np.asarray(prim_closed[a:b], bool) & (sz >= 3), sz - 2, 0)
            self.tri_start[a + 1:b + 1] = running + np.cumsum(k)
            running = int(self.tri_start[b])
        self.n = running

    def __len__(self) -> int:
        return self.n

    def _corners(self, t: np.ndarray, p: np.ndarray) -> np.ndarray:
        j = t - np.asarray(self.tri_start[p])
        base = np.asarray(self.prim_start[p], np.int64)
        vp = self.vertex_point
        return np.stack([np.asarray(vp[base]), np.asarray(vp[base + j + 1]), np.asarray(vp[base + j + 2])],
                        axis=1).astype(np.int64)

    def __getitem__(self, s) -> np.ndarray:
        if isinstance(s, slice):
            a, b, _ = s.indices(self.n)
            if b <= a:
                return np.zeros((0, 3), np.int64)
            ts = self.tri_start
            p0 = int(np.searchsorted(ts, a, "right")) - 1
            p1 = int(np.searchsorted(ts, b - 1, "right")) - 1
            t = np.arange(a, b, dtype=np.int64)
            p = np.searchsorted(np.asarray(ts[p0:p1 + 2]), t, "right") - 1 + p0
            return self._corners(t, p)
        t = np.asarray(s, np.int64)
        p = np.searchsorted(self.tri_start, t, "right") - 1
        return self._corners(t, p)


class _Centres:
    """Triangle centres as an array-like read span by span (what stream.group buckets)."""

    def __init__(self, tris: Tris, points):
        self.tris, self.points = tris, points

    def __len__(self) -> int:
        return len(self.tris)

    def __getitem__(self, s):
        c = self.tris[s]
        return np.asarray(self.points[c.ravel()], np.float32).reshape(-1, 3, 3).mean(axis=1)


# -- the LOD -----------------------------------------------------------------------------------------------
@dataclass
class MeshLevel:
    T: np.ndarray  # (t, 3, 3) float32: each triangle's corners
    chunk_start: np.ndarray  # (k + 1,) int64: chunk c's triangles are chunk_start[c]:chunk_start[c + 1]

    def __len__(self) -> int:
        return len(self.T)


class MeshLOD:
    """Levels of a mesh per chunk of triangles; ``select`` as ``PointLOD.select`` (budget in triangles)."""

    chunk_distance = PointLOD.chunk_distance
    select = PointLOD.select
    select_views = PointLOD.select_views

    def __init__(self, levels: list[MeshLevel], lo, hi, chunk: int, max_error, order=None):
        self.levels, self.lo, self.hi, self.chunk = levels, np.asarray(lo), np.asarray(hi), int(chunk)
        self.k = len(self.lo)
        self.max_error = np.asarray(max_error, np.float64)
        self.nodes = np.stack([np.diff(lv.chunk_start) for lv in levels])  # triangles per level and chunk
        self.order = order  # source triangle (Tris numbering) of each level-0 triangle
        self.folder: Path | None = None

    @staticmethod
    def gather(sel: Selection) -> np.ndarray:
        """The selected triangles' corners, (3 t, 3) float32 (three rows per triangle), in chunk order."""
        out = []
        for c in np.flatnonzero(sel.level >= 0):
            lv = sel.lod.levels[sel.level[c]]
            a, b = lv.chunk_start[c], lv.chunk_start[c + 1]
            if b > a:
                out.append(np.asarray(lv.T[a:b], np.float32).reshape(-1, 3))
        return np.concatenate(out) if out else np.zeros((0, 3), np.float32)


def _canonical(T: np.ndarray) -> np.ndarray:
    """Each triangle's cluster ids rotated so the smallest comes first (winding kept)."""
    r = np.argmin(T, axis=1)
    i = np.arange(len(T))
    return np.stack([T[i, r], T[i, (r + 1) % 3], T[i, (r + 2) % 3]], axis=1)


def _dedupe(ck: np.ndarray, T: np.ndarray, ncl: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Triangles once per chunk, sorted by chunk then cluster ids (one 64-bit key when they fit in it)."""
    if float(ncl) ** 3 * k < 2.0 ** 63:
        n = np.uint64(ncl)
        key = ((ck.astype(np.uint64) * n + T[:, 0].astype(np.uint64)) * n + T[:, 1].astype(np.uint64)) * n \
            + T[:, 2].astype(np.uint64)
        _, first = np.unique(key, return_index=True)
    else:
        o = np.lexsort((T[:, 2], T[:, 1], T[:, 0], ck))
        r = np.concatenate([ck[o, None], T[o]], axis=1)
        keep = np.ones(len(o), bool)
        keep[1:] = (r[1:] != r[:-1]).any(axis=1)
        first = o[keep]
    return ck[first], T[first]


def bucket_levels(C: np.ndarray, P, box, chunk: int):
    """The levels of one bucket: ``C`` (m, 3) corner point indices, ``P`` the points, ``box`` the whole mesh's
    (lo, hi). Returns (order of C, [(corners (t, 3, 3) float32, chunk of each triangle)], max_error (levels, k),
    lo (k, 3), hi (k, 3))."""
    m = len(C)
    V = np.asarray(P[C.ravel()], np.float32).reshape(m, 3, 3)
    order = native.morton_order(V.mean(axis=1))
    C, V = C[order], V[order]
    chunk_id = np.arange(m, dtype=np.int64) // chunk
    k = int(chunk_id[-1]) + 1
    starts = np.minimum(np.arange(k + 1, dtype=np.int64) * chunk, m)
    flat = V.reshape(-1, 3)
    lo = np.minimum.reduceat(flat, starts[:-1] * 3, axis=0)
    hi = np.maximum.reduceat(flat, starts[:-1] * 3, axis=0)
    levels = [(V, chunk_id)]
    U, inv = np.unique(C.ravel(), return_inverse=True)
    inv = inv.reshape(m, 3)
    PU = np.asarray(P[U], np.float64)
    lo3 = np.asarray(box[0], np.float64)
    side = float(np.max(np.asarray(box[1], np.float64) - lo3))  # cubic cells: a flat mesh still merges evenly
    side = side if side > 0 else 1.0
    codes = native.morton_codes(PU.astype(np.float32), lo3.astype(np.float32), (lo3 + side).astype(np.float32))
    so = np.argsort(codes, kind="stable")
    sc = codes[so]
    if native.has("mesh_levels"):
        more, err = native.mesh_levels(sc, so, inv, PU, chunk, DEPTH)
        return order, levels + more, err, lo, hi, starts
    more, err = _levels_np(sc, so, inv, PU, chunk_id, starts, k, m)
    return order, levels + more, err, lo, hi, starts


def _levels_np(sc, so, inv, PU, chunk_id, starts, k: int, m: int):
    """numpy twin of native.mesh_levels (the compiled kernel gives the same bits)."""
    levels = []
    errors = [np.zeros(k)]
    nu = len(sc)
    last = m
    last_clusters = nu
    for d in range(DEPTH - 1, -1, -1):
        key = sc >> np.uint64(3 * (DEPTH - d))
        new = np.empty(nu, bool)
        new[0] = True
        np.not_equal(key[1:], key[:-1], out=new[1:])
        ncl = int(new.sum())
        if ncl == last_clusters and d:
            continue  # nothing merged since the last check: same triangles
        last_clusters = ncl
        cid = np.empty(nu, np.int64)
        cid[so] = np.cumsum(new) - 1
        T = cid[inv]
        ok = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])
        Tk, ck = _canonical(T[ok]), chunk_id[ok]
        if len(Tk):
            ck, Tk = _dedupe(ck, Tk, ncl, k)
        count = len(Tk)
        if count * 2 > last and count:
            continue
        cnt = np.bincount(cid, minlength=ncl).astype(np.float64)
        mean = np.stack([np.bincount(cid, PU[:, a], minlength=ncl) for a in range(3)], axis=1) / cnt[:, None]
        moved = np.sqrt(((PU - mean[cid]) ** 2).sum(axis=1))
        err = np.maximum.reduceat(moved[inv].max(axis=1), starts[:-1])
        errors.append(np.maximum(err, errors[-1]))  # a coarser level is never finer than the one before
        levels.append((mean[Tk].astype(np.float32), ck))
        last = count
        if not count:
            break
    return levels, np.stack(errors)


class _Writer:
    def __init__(self, folder: Path, n: int):
        self.folder, self.n = folder, n
        self.files: dict[str, object] = {}
        self.lens = np.zeros(LEVELS, np.int64)
        self.max_error, self.nodes, self.lo, self.hi = [], [], [], []
        self.order = np.lib.format.open_memmap(folder / "order.npy", mode="w+", dtype=np.int64, shape=(n,))

    def _f(self, name: str):
        f = self.files.get(name)
        if f is None:
            f = self.files[name] = open(self.folder / name, "wb")  # noqa: SIM115 - closed in close()
        return f

    def add(self, ids: np.ndarray, start: int, res) -> None:
        order, levels, errors, lo, hi, _ = res
        self.order[start:start + len(ids)] = ids[order]
        k = len(lo)
        top = len(levels) - 1
        nodes = np.zeros((LEVELS, k), np.int64)
        for lev in range(LEVELS):
            T, ck = levels[min(lev, top)]
            self._f(f"L{lev}.T.f32").write(np.ascontiguousarray(T, "<f4").tobytes())
            nodes[lev] = np.bincount(ck, minlength=k)
            self.lens[lev] += len(T)
        self.nodes.append(nodes)
        self.max_error.append(np.stack([errors[min(lev, top)] for lev in range(LEVELS)]))
        self.lo.append(lo)
        self.hi.append(hi)

    def abort(self) -> None:
        for f in self.files.values():
            f.close()
        self.files.clear()
        self.order = None

    def close(self, chunk: int, box) -> dict:
        for f in self.files.values():
            f.flush()
            os.fsync(f.fileno())
            f.close()
        self.order.flush()
        self.order = None
        nodes = np.concatenate(self.nodes, axis=1)
        np.save(self.folder / "max_error.npy", np.concatenate(self.max_error, axis=1))
        np.save(self.folder / "nodes.npy", nodes)
        np.save(self.folder / "lo.npy", np.concatenate(self.lo).astype(np.float32))
        np.save(self.folder / "hi.npy", np.concatenate(self.hi).astype(np.float32))
        meta = {"format": FORMAT, "n": int(self.n), "chunk": int(chunk), "levels": LEVELS,
                "chunks": int(nodes.shape[1]), "level_tris": [int(x) for x in self.lens],
                "bounds": [list(map(float, box[0])), list(map(float, box[1]))]}
        tmp = self.folder / "meta.json.tmp"
        tmp.write_text(json.dumps(meta, indent=1))
        os.replace(tmp, self.folder / "meta.json")
        return meta


def _parts(geo):
    if isinstance(geo, tuple):
        return geo
    return geo.P, geo.prim_start, geo.vertex_point, geo.prim_closed


def build(geo, chunk: int | None = None, folder: str | Path | None = None, per_bucket: int | None = None,
          progress=None, cancel: threading.Event | None = None, on_box=None, _open: bool = True) -> MeshLOD | None:
    """A MeshLOD of ``geo`` (a Geometry, or (P, prim_start, vertex_point, prim_closed)), built out of core into
    ``folder`` (default: a scratch folder removed when the LOD is freed). Arguments as ``stream.build``;
    ``per_bucket`` counts triangles (default ``ORRUNFX_STREAM_BUCKET_ROWS`` / 4), ``chunk`` too (default CHUNK)."""
    P, prim_start, vertex_point, prim_closed = _parts(geo)
    chunk = CHUNK if chunk is None else int(chunk)
    tris = Tris(prim_start, vertex_point, prim_closed)
    n = len(tris)
    if n == 0:
        raise ValueError("no triangles")
    per_bucket = per_bucket or max(1, stream.bucket_rows() // 4)
    scratch = folder is None
    folder = Path(folder) if folder is not None else stream._scratch_folder()
    folder.mkdir(parents=True, exist_ok=True)
    try:
        box = stream.bounds(P)
        if on_box is not None:
            on_box(box)
        idx, starts, _ = stream.group(_Centres(tris, P), per_bucket)
        if cancel is not None and cancel.is_set():
            raise stream.Cancelled("streamed mesh LOD build cancelled")
        w = _Writer(folder, n)
        try:
            _fill(w, tris, P, box, idx, starts, chunk, progress, cancel)
        except BaseException:
            w.abort()
            raise
        meta = w.close(chunk, box)
    except BaseException:
        if scratch:
            shutil.rmtree(folder, ignore_errors=True)
        raise
    if not _open:
        return None
    lod = open_mesh(folder, meta)
    if scratch:
        weakref.finalize(lod, stream._remove_later, str(folder))
    return lod


def _fill(w: _Writer, tris: Tris, P, box, idx, starts, chunk, progress, cancel) -> None:
    def make(j: int):
        a, b = int(starts[j]), int(starts[j + 1])
        ids = np.asarray(idx[a:b])
        return ids, a, bucket_levels(tris[ids], P, box, chunk)

    nb = len(starts) - 1
    todo = [j for j in range(nb) if starts[j + 1] > starts[j]]
    biggest = int(np.diff(starts).max()) if nb else 1
    avail, total = spill.ram()
    room = max(0, avail - spill.reserve(total)) // max(1, biggest * BYTES_PER_TRI)
    nw = int(max(1, min(4, rows.workers(), room // 2)))
    with ThreadPoolExecutor(max_workers=nw) as pool:
        futs = {}
        try:
            for i, j in enumerate(todo):
                for jj in todo[i:i + nw + 1]:
                    if jj not in futs:
                        futs[jj] = pool.submit(make, jj)
                if cancel is not None and cancel.is_set():
                    raise stream.Cancelled("streamed mesh LOD build cancelled")
                w.add(*futs.pop(j).result())
                if progress is not None:
                    progress(i + 1, len(todo))
        finally:
            for f in futs.values():
                f.cancel()


def open_mesh(folder: str | Path, meta: dict | None = None) -> MeshLOD:
    """A streamed mesh LOD saved in ``folder`` (levels memory mapped)."""
    folder = Path(folder)
    if meta is None:
        meta = json.loads((folder / "meta.json").read_text())
    if meta.get("format") != FORMAT:
        raise ValueError(f"{folder}: not an {FORMAT} folder")
    nodes = np.load(folder / "nodes.npy")
    levels = []
    for lev in range(meta["levels"]):
        cs = np.zeros(nodes.shape[1] + 1, np.int64)
        cs[1:] = np.cumsum(nodes[lev])
        levels.append(MeshLevel(stream._map(folder / f"L{lev}.T.f32", "<f4", (meta["level_tris"][lev], 3, 3)), cs))
    lod = MeshLOD(levels, np.load(folder / "lo.npy"), np.load(folder / "hi.npy"), meta["chunk"],
                  np.load(folder / "max_error.npy"), np.load(folder / "order.npy", mmap_mode="r"))
    lod.folder = folder
    return lod


# -- background builds for the viewport ------------------------------------------------------------------
def _make_mesh(parts, _radius, _attrs, progress, cancel, on_box):
    key = stream.content_key(FORMAT, *parts, cancel=cancel) if stream.cache_enabled() else None
    est = 3 * len(parts[2]) * 20  # about 50 bytes a triangle over all levels, from the corner count

    def build_into(folder):
        return build(parts, folder=folder, progress=progress, cancel=cancel, on_box=on_box, _open=folder is None)

    return stream.cached(key, est, build_into, open_mesh, on_box)


class _Parts(tuple):
    """The mesh arrays as one sequence for stream.View (its length is the triangle count's stand-in)."""


def view(geo) -> stream.View:
    """The background build of ``geo``'s mesh LOD, once per points array (copy-on-write: a changed mesh has new
    arrays), shared and cached like ``stream.view``."""
    parts = _Parts(_parts(geo))
    return stream._view(*stream._view_key("mesh", *parts), lambda: stream.View(parts, 0.0, None, make=_make_mesh))
