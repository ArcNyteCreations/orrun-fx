# SPDX-License-Identifier: GPL-3.0-or-later
"""Streamed level of detail: draw a huge or spilled point set without reading it whole
(docs/NATIVE_CORE.md "Streamed results").

``build(points)`` makes a ``lod.PointLOD`` out of core. It reads the points span by span (they may be a spilled
memory-mapped array, core/spill.py, bigger than RAM) and never holds more than a few buckets of them:

1. **Bounds** of the finite points, span by span.
2. **Buckets.** Each point's 63-bit Morton code in those bounds; a histogram of the top ``CELL_BITS`` bits; runs
   of cells in Z-order joined into buckets of about ``bucket_rows`` points. A bucket is a compact region.
3. **Counting sort** of the point indices by bucket into one int64 index array (spilled when big). Inside a
   bucket the indices stay in rising order, so step 4 reads the source front to back.
4. **One PointLOD per bucket** (several buckets at once on threads), written in bucket order to raw files in a
   folder: level ``l``'s node centres, radii, leaf counts and first leaves, the chunk boxes and the order. Each
   bucket is padded to ``LEVELS`` levels by repeating its top level (one node per chunk), so every chunk has
   every level and the files stay in chunk order. The per-chunk errors and node counts are kept small in RAM.

The result is an ordinary ``PointLOD`` whose level arrays are memory maps of those files: ``select`` reads only
the small per-chunk tables, and ``Selection.gather`` pages in only the chunks it draws. A set that fits one
bucket gives the very same nodes as ``PointLOD.build`` (tests/core/test_stream.py).

``view(points)`` builds in the background, once per array (an array's buffer never changes after a node made
it: copy-on-write), for the viewport. ``save``/``open`` keep a streamed LOD in a folder: ``meta.json`` (format
``orrunfx.stream/1``, written last, so a folder without it is an unfinished build) and raw little-endian
files that numpy alone can map, so Orrun Render can read it without importing Orrun FX. The same format holds
splat streams (meta ``kind`` "splats", below) and the unified field's brick stores (``kind`` "bricks",
``orrunfx.unified.bricks``), which ``open_lod`` refuses.

Settings: ``ORRUNFX_STREAM_BUCKET_ROWS`` (default 8,388,608 points per bucket), ``ORRUNFX_STREAM_WORKERS``
(buckets built at once, default up to 4 as free RAM allows). Nothing here imports Qt.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
import uuid
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import native, rows, spill
from .lod import Level, PointLOD

FORMAT = "orrunfx.stream/1"
LEVELS = 22  # PointLOD.build never makes more: each level adds >= 3 Morton bits of 63, plus the points
CELL_BITS = 21  # buckets are runs of 2^21 octree cells (7 levels below the root)
BUCKET_ROWS = 1 << 23
STALE_SECONDS = 24 * 3600.0


def bucket_rows() -> int:
    v = os.environ.get("ORRUNFX_STREAM_BUCKET_ROWS", "").strip()
    try:
        return max(1, int(v)) if v else BUCKET_ROWS
    except ValueError:
        return BUCKET_ROWS


BUCKET_BYTES_PER_ROW = 110  # measured peak RAM of PointLOD.build per point (8M points: ~0.9 GB)


def _workers(per_bucket: int = BUCKET_ROWS, bytes_per_row: int = BUCKET_BYTES_PER_ROW) -> int:
    """Buckets built at once: ``ORRUNFX_STREAM_WORKERS``, else up to 4, fewer when free RAM (less the spill
    reserve) can't hold them: peak RAM stays a few buckets whatever the point count."""
    v = os.environ.get("ORRUNFX_STREAM_WORKERS", "").strip()
    try:
        if v:
            return max(1, int(v))
    except ValueError:
        pass
    avail, total = spill.ram()
    room = max(0, avail - spill.reserve(total)) // max(1, per_bucket * bytes_per_row)
    return int(max(1, min(4, rows.workers(), room // 2)))  # each in flight may have one result waiting


# -- the passes over the source ----------------------------------------------------------------------------
def _span_f32(points: np.ndarray, a: int, b: int) -> np.ndarray:
    return np.ascontiguousarray(points[a:b], dtype=np.float32)


def bounds(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(lo, hi) float64 of the finite points, read span by span (zeros when none is finite)."""
    n = len(points)
    sp = rows.spans(n)
    lo = np.full((len(sp), 3), np.inf)
    hi = np.full((len(sp), 3), -np.inf)
    index = {a: i for i, (a, _) in enumerate(sp)}

    def job(a: int, b: int) -> None:
        p = _span_f32(points, a, b)
        p = p[np.isfinite(p).all(axis=1)]
        if len(p):
            lo[index[a]], hi[index[a]] = p.min(0), p.max(0)

    rows.run(job, n)
    lo, hi = lo.min(0), hi.max(0)
    if not np.isfinite(lo).all():
        return np.zeros(3), np.zeros(3)
    return lo, hi


def _codes(points, a, b, lo, hi) -> np.ndarray:
    return native.morton_codes(_span_f32(points, a, b), lo.astype(np.float32), hi.astype(np.float32))


def _buckets(points, lo, hi, per_bucket: int) -> tuple[np.ndarray, int]:
    """The bucket of each top-level cell (cells in Z-order, joined into runs of about ``per_bucket`` points)
    and the number of buckets."""
    shift = np.uint64(63 - CELL_BITS)
    hist = np.zeros(1 << CELL_BITS, np.int64)
    lock = threading.Lock()

    def job(a: int, b: int) -> None:
        h = np.bincount((_codes(points, a, b, lo, hi) >> shift).astype(np.int64), minlength=len(hist))
        with lock:
            np.add(hist, h, out=hist)

    rows.run(job, len(points))
    before = np.cumsum(hist) - hist
    raw = before // per_bucket  # a bucket holds at most per_bucket points plus one cell
    used, cell_bucket = np.unique(raw, return_inverse=True)
    return cell_bucket.astype(np.int64), len(used)


def _sort_by_bucket(points, lo, hi, cell_bucket: np.ndarray, nb: int) -> tuple[np.ndarray, np.ndarray]:
    """(index array of the points grouped by bucket, rising inside each bucket; bucket starts (nb + 1,))."""
    n = len(points)
    shift = np.uint64(63 - CELL_BITS)
    sp = rows.spans(n)
    index = {a: i for i, (a, _) in enumerate(sp)}
    counts = np.zeros((len(sp), nb), np.int64)

    def bucket_of(a, b):
        return cell_bucket[(_codes(points, a, b, lo, hi) >> shift).astype(np.int64)]

    def count(a: int, b: int) -> None:
        counts[index[a]] = np.bincount(bucket_of(a, b), minlength=nb)

    rows.run(count, n)
    starts = np.zeros(nb + 1, np.int64)
    starts[1:] = np.cumsum(counts.sum(0))
    # where span s writes its first point of bucket j: bucket start + what earlier spans wrote there
    offsets = starts[:-1][None, :] + np.cumsum(counts, axis=0) - counts
    out = spill.empty(n, np.int64)

    def scatter(a: int, b: int) -> None:
        bk = bucket_of(a, b)
        o = np.argsort(bk, kind="stable")
        bs = bk[o]
        c = np.bincount(bs, minlength=nb)
        first = np.cumsum(c) - c
        rank = np.arange(len(bs), dtype=np.int64) - first[bs]
        out[offsets[index[a]][bs] + rank] = o + a

    rows.run(scatter, n)
    return out, starts


class _Rows:
    """Rows ``ids`` of ``points`` as an array-like that is read span by span (never gathered whole)."""

    def __init__(self, points, ids):
        self.points, self.ids = points, ids

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, s: slice):
        return self.points[np.asarray(self.ids[s])]


MAX_DEPTH = 3  # 3 x 21 bits: the full Morton precision


def group(points, per_bucket: int, depth: int = 0, on_box=None) -> tuple[np.ndarray, np.ndarray, tuple]:
    """(positions in ``points`` grouped into buckets, rising inside each; bucket starts; bounds). A bucket over
    twice ``per_bucket`` (the points crowd one top-level cell: a dense region far from a stray point) is grouped
    again inside its own tighter bounds; one that still can't split (identical points) is cut by index."""
    box = bounds(points)
    if on_box is not None:
        on_box(box)
    cell_bucket, nb = _buckets(points, *box, per_bucket)
    idx, starts = _sort_by_bucket(points, *box, cell_bucket, nb)
    cuts = [starts[:1]]
    for j in range(nb):
        a, b = int(starts[j]), int(starts[j + 1])
        if b - a <= 2 * per_bucket:
            cuts.append(np.array([b], np.int64))
            continue
        sub_starts = None
        if depth + 1 < MAX_DEPTH and _spread(box):
            seg = idx[a:b]
            sub_idx, sub_starts, _ = group(_Rows(points, seg), per_bucket, depth + 1)
            if len(sub_starts) > 2:  # it split: positions inside the bucket -> positions in points
                mapped = spill.empty(b - a, np.int64)
                for x, y in rows.spans(b - a):
                    mapped[x:y] = seg[np.asarray(sub_idx[x:y])]
                idx[a:b] = mapped
            else:
                sub_starts = None
        if sub_starts is None:
            k = -(-(b - a) // per_bucket)
            sub_starts = np.linspace(0, b - a, k + 1).astype(np.int64)
        cuts.append(a + np.asarray(sub_starts[1:], np.int64))
    return idx, np.concatenate(cuts).astype(np.int64), box


def _spread(box) -> bool:
    return bool((np.asarray(box[1]) > np.asarray(box[0])).any())


# -- writing the levels ----------------------------------------------------------------------------------
class _Writer:
    """Appends each bucket's levels to raw files, in bucket order."""

    def __init__(self, folder: Path, n: int, attrs: dict | None = None, kinds: dict | None = None,
                 meta: dict | None = None):
        self.folder = folder
        self.n = n
        self.attrs = dict(attrs or {})  # name -> width
        # name -> file suffix (f16, f32, i32, u8); by default f16 for colours and directions, else f32
        self.kinds = {k: (kinds or {}).get(k) or _attr_kind(k) for k in self.attrs}
        self.meta = dict(meta or {})  # extra meta.json fields (e.g. kind "splats")
        self.files: dict[str, object] = {}
        self.lens = np.zeros(LEVELS, np.int64)
        self.max_error: list[np.ndarray] = []
        self.nodes: list[np.ndarray] = []
        self.lo: list[np.ndarray] = []
        self.hi: list[np.ndarray] = []
        self.order = np.lib.format.open_memmap(folder / "order.npy", mode="w+", dtype=np.int64, shape=(n,)) \
            if n else np.zeros(0, np.int64)

    def _f(self, name: str):
        f = self.files.get(name)
        if f is None:
            f = self.files[name] = open(self.folder / name, "wb")  # noqa: SIM115 - closed in close()
        return f

    def add(self, ids: np.ndarray, start: int, lod: PointLOD, level_attrs: list[dict] | None = None) -> None:
        """``level_attrs`` (one dict per level of ``lod``) replaces the levels' own ``attrs`` (splats)."""
        self.order[start:start + len(ids)] = ids[lod.order]
        top = len(lod.levels) - 1
        for lev in range(LEVELS):
            lv = lod.levels[min(lev, top)]
            la = lv.attrs if level_attrs is None else level_attrs[min(lev, top)]
            self._f(f"L{lev}.P.f32").write(np.ascontiguousarray(lv.P, "<f4").tobytes())
            self._f(f"L{lev}.R.f32").write(np.ascontiguousarray(lv.R, "<f4").tobytes())
            for name, kind in self.kinds.items():
                v = np.asarray(la[name])
                if kind in _INT_RANGE and len(v) and (v.min() < _INT_RANGE[kind][0] or v.max() > _INT_RANGE[kind][1]):
                    raise ValueError(f"{name} must be in {_INT_RANGE[kind]} to be stored as {kind}")
                self._f(f"L{lev}.{name}.{kind}").write(np.ascontiguousarray(v, _DTYPES[kind]).tobytes())
            if lev:
                first = np.arange(len(lv), dtype=np.int64) if lv.first is None else lv.first
                self._f(f"L{lev}.count.i64").write(np.ascontiguousarray(lv.count, "<i8").tobytes())
                self._f(f"L{lev}.first.i64").write(np.ascontiguousarray(first + start, "<i8").tobytes())
            self.lens[lev] += len(lv)
        pad = [lod.max_error[min(lev, top)] for lev in range(LEVELS)]
        self.max_error.append(np.stack(pad))
        self.nodes.append(np.stack([lod.nodes[min(lev, top)] for lev in range(LEVELS)]))
        self.lo.append(lod.lo)
        self.hi.append(lod.hi)

    def abort(self) -> None:
        """Close everything without committing (a failed or cancelled build), so the folder can go."""
        for f in self.files.values():
            f.close()
        self.files.clear()
        self.order = np.zeros(0, np.int64)  # drops the order map

    def close(self, chunk: int, box) -> dict:
        for f in self.files.values():
            f.flush()
            os.fsync(f.fileno())
            f.close()
        if isinstance(self.order, np.memmap):
            self.order.flush()
            del self.order
        for lev in range(LEVELS):  # every level file exists, even with no points (an empty splat surface)
            for name in [f"L{lev}.P.f32", f"L{lev}.R.f32"] + [f"L{lev}.{k}.{v}" for k, v in self.kinds.items()] \
                    + ([f"L{lev}.count.i64", f"L{lev}.first.i64"] if lev else []):
                (self.folder / name).touch()
        if self.nodes:
            nodes = np.concatenate(self.nodes, axis=1)
            max_error = np.concatenate(self.max_error, axis=1)
            lo, hi = np.concatenate(self.lo).astype(np.float32), np.concatenate(self.hi).astype(np.float32)
        else:
            nodes, max_error = np.zeros((LEVELS, 0), np.int64), np.zeros((LEVELS, 0))
            lo = hi = np.zeros((0, 3), np.float32)
        np.save(self.folder / "max_error.npy", max_error)
        np.save(self.folder / "nodes.npy", nodes)
        np.save(self.folder / "lo.npy", lo)
        np.save(self.folder / "hi.npy", hi)
        if not self.n:
            np.save(self.folder / "order.npy", np.zeros(0, np.int64))
        meta = {"format": FORMAT, "n": int(self.n), "chunk": int(chunk), "levels": LEVELS,
                "chunks": int(nodes.shape[1]), "level_nodes": [int(x) for x in self.lens],
                "bounds": [list(map(float, box[0])), list(map(float, box[1]))],
                "attrs": {k: {"width": int(w), "dtype": _DTYPES[self.kinds[k]]} for k, w in self.attrs.items()},
                **self.meta}
        tmp = self.folder / "meta.json.tmp"
        tmp.write_text(json.dumps(meta, indent=1))
        os.replace(tmp, self.folder / "meta.json")  # the commit: a folder without meta.json is unfinished
        return meta


def _check_attrs(attrs: dict | None, n: int) -> dict:
    out = {}
    for k, v in (attrs or {}).items():
        if not k.replace("_", "").isalnum():
            raise ValueError(f"attribute name {k!r}: letters, digits and _ only (it names a file)")
        if len(v) != n:
            raise ValueError(f"attribute {k!r} needs one row per point ({n}), got {len(v)}")
        out[k] = v
    return out


_DTYPES = {"f16": "<f2", "f32": "<f4", "i32": "<i4", "u8": "|u1"}
_SUFFIX = {v: k for k, v in _DTYPES.items()}
_INT_RANGE = {"i32": (-(1 << 31), (1 << 31) - 1), "u8": (0, 255)}
HALF_ATTRS = {"Cd", "Alpha", "N"}  # colours and directions: float16 is plenty for drawing


def _attr_kind(name: str) -> str:
    """float16 for colours and directions, float32 for the rest (sizes such as ``scale`` span far more)."""
    return "f16" if name in HALF_ATTRS else "f32"


def _width(a) -> int:
    return int(np.prod(np.shape(a)[1:], dtype=np.int64)) if np.ndim(a) > 1 else 1


def build(points, radius=0.0, chunk: int | None = None, folder: str | Path | None = None,
          per_bucket: int | None = None, progress=None, cancel: threading.Event | None = None,
          on_box=None, attrs: dict | None = None, _open: bool = True) -> PointLOD | None:
    """A PointLOD of ``points`` (n, 3), built out of core into ``folder`` (default: a scratch folder under the
    spill folder, removed when the LOD is freed). ``radius`` is a number or one per point. ``attrs`` (name -> one
    row per point, e.g. ``Cd``) go to every level as the mean over each node's points (float16 for colours and
    directions, float32 for the rest).
    ``progress(done, total)`` is called after each bucket; setting ``cancel`` stops between buckets (raises
    ``Cancelled``); ``on_box((lo, hi))`` gets the bounds after the first pass, long before the LOD is ready."""
    from .chunks import CHUNK

    chunk = CHUNK if chunk is None else int(chunk)
    n = len(points)
    if n == 0:
        raise ValueError("no points")
    attrs = _check_attrs(attrs, n)
    per_bucket = per_bucket or bucket_rows()
    scratch = folder is None
    folder = Path(folder) if folder is not None else _scratch_folder()
    folder.mkdir(parents=True, exist_ok=True)
    try:
        idx, starts, box = group(points, per_bucket, on_box=on_box)
        nb = len(starts) - 1
        if cancel is not None and cancel.is_set():
            raise Cancelled("streamed LOD build cancelled")
        per_point_r = bool(np.ndim(radius))
        w = _Writer(folder, n, {k: _width(v) for k, v in attrs.items()})
        try:
            _fill(w, points, radius, per_point_r, idx, starts, nb, chunk, progress, cancel, attrs)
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
    lod = open_lod(folder, meta)
    if scratch:
        weakref.finalize(lod, _remove_later, str(folder))
    return lod


def _fill(w: _Writer, points, radius, per_point_r: bool, idx, starts, nb: int, chunk: int, progress, cancel,
          attrs: dict | None = None):
    """Build each bucket's PointLOD (a few at once) and write them in bucket order."""

    def make(j: int):
        a, b = int(starts[j]), int(starts[j + 1])
        ids = np.asarray(idx[a:b])
        p = np.asarray(points[ids], dtype=np.float32)
        r = np.asarray(radius[ids], dtype=np.float32) if per_point_r else radius
        at = {k: np.asarray(v[ids]) for k, v in (attrs or {}).items()}
        return ids, a, PointLOD.build(p, r, chunk, attrs=at)

    todo = [j for j in range(nb) if starts[j + 1] > starts[j]]
    biggest = int(np.diff(starts).max()) if nb else 1
    nw = _workers(biggest)
    with ThreadPoolExecutor(max_workers=nw) as pool:
        futs = {}
        try:
            for i, j in enumerate(todo):
                for jj in todo[i:i + nw + 1]:
                    if jj not in futs:
                        futs[jj] = pool.submit(make, jj)
                if cancel is not None and cancel.is_set():
                    raise Cancelled("streamed LOD build cancelled")
                w.add(*futs.pop(j).result())
                if progress is not None:
                    progress(i + 1, len(todo))
        finally:
            for f in futs.values():
                f.cancel()


class Cancelled(RuntimeError):
    pass


# -- reading a folder ------------------------------------------------------------------------------------
def _map(path: Path, dtype, shape):
    if not shape[0]:
        return np.zeros(shape, dtype)
    return np.memmap(path, dtype=dtype, mode="r", shape=shape)


def open_lod(folder: str | Path, meta: dict | None = None) -> PointLOD:
    """A streamed LOD saved in ``folder`` (its levels stay on disk, memory mapped)."""
    folder = Path(folder)
    if meta is None:
        meta = json.loads((folder / "meta.json").read_text())
    if meta.get("format") != FORMAT:
        raise ValueError(f"{folder}: not an {FORMAT} folder")
    if meta.get("kind") == "bricks":  # the unified field's brick store shares the format, not the layout
        raise ValueError(f"{folder}: a brick store; open it with orrunfx.unified.bricks.open_store")
    nodes = np.load(folder / "nodes.npy")
    levels = []
    for lev in range(meta["levels"]):
        m = meta["level_nodes"][lev]
        cs = np.zeros(nodes.shape[1] + 1, np.int64)
        cs[1:] = np.cumsum(nodes[lev])
        P = _map(folder / f"L{lev}.P.f32", "<f4", (m, 3))
        R = _map(folder / f"L{lev}.R.f32", "<f4", (m,))
        A = {k: _map(folder / f"L{lev}.{k}.{_SUFFIX[a['dtype']]}", a["dtype"], (m, a["width"]))
             for k, a in meta.get("attrs", {}).items()}
        if lev == 0:  # the points themselves: one leaf each, nothing stored
            levels.append(Level(P, R, np.broadcast_to(np.int64(1), (m,)), cs, attrs=A))
        else:
            levels.append(Level(P, R, _map(folder / f"L{lev}.count.i64", "<i8", (m,)), cs,
                                _map(folder / f"L{lev}.first.i64", "<i8", (m,)), A))
    order = np.load(folder / "order.npy", mmap_mode="r") if meta["n"] else np.zeros(0, np.int64)
    lod = PointLOD(order, levels, np.load(folder / "lo.npy"), np.load(folder / "hi.npy"), meta["chunk"],
                   max_error=np.load(folder / "max_error.npy"))
    lod.folder = folder
    return lod


def save(lod: PointLOD, folder: str | Path) -> Path:
    """Copy a streamed LOD's folder (``build(folder=...)`` writes one in place instead)."""
    src = getattr(lod, "folder", None)
    if src is None:
        raise ValueError("not a streamed LOD (build it with stream.build)")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(src).iterdir(), key=lambda p: p.name == "meta.json"):  # meta.json last
        if f.is_dir():  # a splat stream's hair/
            shutil.copytree(f, folder / f.name, dirs_exist_ok=True)
        else:
            shutil.copyfile(f, folder / f.name)
    return folder


# -- scratch folders -------------------------------------------------------------------------------------
def _root() -> Path:
    return spill.spill_dir() / "lod"


def _pid_alive(pid: int) -> bool:
    if os.name != "posix":
        return True  # left to the age rule
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def sweep(root: Path | None = None, prefix: str | None = None) -> int:
    """Remove scratch folders left by processes that died (or older than a day): how many. ``prefix`` limits it
    to folders named ``<prefix>-<pid>-...`` (the LOD cache's unfinished builds)."""
    root = root or _root()
    gone = 0
    if not root.is_dir():
        return 0
    for d in list(root.iterdir()):
        if prefix is not None and not d.name.startswith(prefix + "-"):
            continue
        try:
            pid = int(d.name.split("-")[1])
            old = time.time() - d.stat().st_mtime > STALE_SECONDS
        except (IndexError, ValueError, OSError):  # not ours, or another sweeper took it first
            continue
        if pid != os.getpid() and (old or not _pid_alive(pid)):
            shutil.rmtree(d, ignore_errors=True)
            gone += 1
    return gone


_swept = False
_sweep_lock = threading.Lock()


def _scratch_folder() -> Path:
    global _swept
    root = _root()
    root.mkdir(parents=True, exist_ok=True)
    with _sweep_lock:
        if not _swept:
            _swept = True
            sweep(root)
    return Path(tempfile.mkdtemp(prefix=f"lod-{os.getpid()}-{uuid.uuid4().hex[:8]}-", dir=root))


def _remove_later(folder: str) -> None:
    """Remove a scratch folder (Windows can't while a map is open: then the sweep takes it later)."""
    shutil.rmtree(folder, ignore_errors=True)


# -- the LOD cache: built LOD kept across restarts --------------------------------------------------------
# A finished build is moved (one rename, so it is whole or absent) into a folder named by the content key of what
# it was built from, under the LOD cache folder; the next session finds it there instead of building again. The
# key hashes the source arrays span by span (on threads), or for an array mapped from the disk node cache uses
# that file's name, which is already a content key. Least recently used folders go when the cache is over its
# budget; folders open in this process are kept.
CACHE_VERSION = 1  # bump when a build would come out different for the same input


def cache_enabled() -> bool:
    return os.environ.get("ORRUNFX_LOD_CACHE", "1").strip().lower() not in ("0", "off", "false", "no")


def cache_dir() -> Path:
    """``ORRUNFX_LOD_CACHE_DIR``, else ``lod`` beside the disk node cache folder."""
    env = os.environ.get("ORRUNFX_LOD_CACHE_DIR")
    if env:
        return Path(env)
    from .nodecache import default_dir

    return default_dir().parent / "lod"


def cache_budget() -> int:
    try:
        return int(float(os.environ.get("ORRUNFX_LOD_CACHE_GB", "") or 20.0) * (1 << 30))
    except ValueError:
        return 20 << 30


def content_key(*parts, cancel: threading.Event | None = None) -> str:
    """A hex key of ``parts`` (strings, numbers, arrays), with the format and builder versions. Arrays are
    hashed span by span on the row pool (hashlib lets go of the GIL), except ones mapped from node cache files."""
    from .nodecache import array_key

    h = hashlib.blake2b(digest_size=20)
    h.update(f"{FORMAT}|{CACHE_VERSION}".encode())
    for x in parts:
        if isinstance(x, str):
            h.update(b"s" + x.encode() + b"\0")
            continue
        if x is None or not np.ndim(x):
            h.update(b"n" + repr(None if x is None else float(x)).encode() + b"\0")
            continue
        a = np.asarray(x)
        known = array_key(a)
        if known is not None:
            h.update(b"k" + known.encode() + b"\0")
            continue
        h.update(f"a{a.dtype.str}{a.shape}".encode())
        n = len(a)
        sp = rows.spans(n)
        digests = [b""] * len(sp)
        index = {s: i for i, (s, _) in enumerate(sp)}

        def job(s: int, e: int, a=a, digests=digests, index=index) -> None:
            if cancel is not None and cancel.is_set():
                return
            digests[index[s]] = hashlib.blake2b(np.ascontiguousarray(a[s:e]).data, digest_size=16).digest()

        rows.run(job, n)
        if cancel is not None and cancel.is_set():
            raise Cancelled("streamed LOD build cancelled")
        h.update(b"".join(digests))
    return h.hexdigest()


_open_cached: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_cache_lock = threading.Lock()


def cache_get(key: str, opener=None):
    """The cached LOD of ``key`` (opened with ``opener``, default ``open_lod``), or None. A folder that won't
    open is removed."""
    folder = cache_dir() / key
    meta = folder / "meta.json"
    if not meta.is_file():
        return None
    try:
        lod = (opener or open_lod)(folder)
    except Exception:  # noqa: BLE001 - damaged or from another format: build again
        shutil.rmtree(folder, ignore_errors=True)
        return None
    try:
        os.utime(meta)  # least recently used goes first
    except OSError:
        pass
    _open_cached[str(folder)] = lod
    return lod


def cache_tmp() -> Path:
    """A new folder to build into, inside the cache folder (so the commit is a rename on one disk)."""
    root = cache_dir()
    root.mkdir(parents=True, exist_ok=True)
    with _cache_lock:
        global _cache_swept
        if not _cache_swept:
            _cache_swept = True
            sweep(root, prefix="tmp")
    return Path(tempfile.mkdtemp(prefix=f"tmp-{os.getpid()}-", dir=root))


_cache_swept = False


def cache_put(key: str, tmp: Path, opener=None):
    """Move a finished build from ``tmp`` into the cache as ``key`` and open it from there. Another process
    may have put the same key first: then that copy is used. Trims the cache to its budget afterwards."""
    folder = cache_dir() / key
    try:
        os.replace(tmp, folder)
    except OSError:
        if not (folder / "meta.json").is_file():
            raise
    lod = (opener or open_lod)(folder)
    _open_cached[str(folder)] = lod
    try:
        trim_cache(keep={str(folder)})
    except OSError:
        pass
    return lod


def _folder_bytes(d: Path) -> int:
    total = 0
    for f in os.scandir(d):
        try:
            total += _folder_bytes(Path(f.path)) if f.is_dir() else f.stat().st_size  # a splat stream's hair/
        except OSError:
            pass
    return total


def trim_cache(budget: int | None = None, keep=()) -> int:
    """Remove the least recently used cached LODs until the cache fits ``budget`` bytes: how many went."""
    root = cache_dir()
    if not root.is_dir():
        return 0
    budget = cache_budget() if budget is None else budget
    entries = []
    for d in os.scandir(root):
        if not d.is_dir() or d.name.startswith("tmp-"):
            continue
        try:
            entries.append(((Path(d.path) / "meta.json").stat().st_mtime, d.path, _folder_bytes(Path(d.path))))
        except OSError:
            continue
    total = sum(e[2] for e in entries)
    gone = 0
    busy = set(keep) | set(_open_cached.keys())
    for _, path, size in sorted(entries):
        if total <= budget:
            break
        if path in busy:
            continue
        shutil.rmtree(path, ignore_errors=True)
        if not Path(path).exists():
            total -= size
            gone += 1
    return gone


def cache_info() -> dict:
    root = cache_dir()
    items = [Path(d.path) for d in os.scandir(root) if d.is_dir() and not d.name.startswith("tmp-")] \
        if root.is_dir() else []
    return {"dir": str(root), "enabled": cache_enabled(), "entries": len(items),
            "bytes": sum(_folder_bytes(d) for d in items), "budget_bytes": cache_budget()}


def clear_cache() -> int:
    """Remove every cached LOD not open in this process: how many."""
    return trim_cache(budget=0)


# -- background builds for the viewport ------------------------------------------------------------------
def _root_array(a: np.ndarray) -> np.ndarray:
    while isinstance(a.base, np.ndarray):
        a = a.base
    return a


_one_build = threading.Semaphore(1)  # one background build at a time: each already uses several threads
KEEP_VIEWS = 4  # finished views kept for arrays still alive (a display node and a few templates)


class View:
    """A streamed LOD being built on a thread (one build at a time; queued ones wait). ``box`` (lo, hi) is set
    after the first pass; ``lod`` is set when ``ready``; ``error`` holds a failure (``Cancelled`` too);
    ``progress`` is 0..1."""

    def __init__(self, points: np.ndarray, radius=0.0, attrs: dict | None = None, make=None):
        self.n = len(points)
        self.from_cache = False  # True when the LOD came from the LOD cache (built in an earlier session)
        self.box: tuple[np.ndarray, np.ndarray] | None = None
        self.lod: PointLOD | None = None
        self.error: BaseException | None = None
        self.progress = 0.0
        self.used = time.monotonic()
        self._done = threading.Event()
        self._cancel = threading.Event()
        self._make = make or _make_points
        self._thread = threading.Thread(target=self._run, args=(points, radius, attrs), name="orrunfx-stream-lod",
                                        daemon=True)
        self._thread.start()

    def _run(self, points, radius, attrs) -> None:
        try:
            while not _one_build.acquire(timeout=0.1):  # queued: give up at once when cancelled
                if self._cancel.is_set():
                    raise Cancelled("streamed LOD build cancelled")
            try:
                if self._cancel.is_set():
                    raise Cancelled("streamed LOD build cancelled")

                def prog(i, t):
                    self.progress = i / max(t, 1)

                def box(b):
                    self.box = b

                self.lod, self.from_cache = self._make(points, radius, attrs, prog, self._cancel, box)
            finally:
                _one_build.release()
        except BaseException as e:  # noqa: BLE001 - reported through .error
            self.error = e
        finally:
            self.progress = 1.0
            self._done.set()

    @property
    def ready(self) -> bool:
        return self.lod is not None

    @property
    def done(self) -> bool:
        return self._done.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._done.wait(timeout)

    def cancel(self) -> None:
        self._cancel.set()


_views: dict[tuple, tuple[list, View]] = {}
_views_lock = threading.Lock()


SCALE_RADIUS = "|scale|"  # radius = the length of attribute ``scale`` per point (an object cloud's boxes)


def _scale_radius(scale) -> np.ndarray:
    """|scale| per point, span by span (the cloud may be spilled; the result spills when big)."""
    out = spill.empty(len(scale), np.float32)

    def job(a: int, b: int) -> None:
        x = np.asarray(scale[a:b], np.float64).reshape(b - a, -1)
        out[a:b] = np.sqrt((x * x).sum(axis=1))

    rows.run(job, len(scale))
    return out


def cached(key: str | None, est_bytes: int, build_into, opener, on_box=None):
    """(LOD, came from the cache) for a viewport build: the LOD cache's copy of ``key`` when it has one, else
    ``build_into(folder)`` there and kept. With the cache off (``key`` None), too small for this build, or
    failing (no room, read-only folder), it builds into a scratch folder instead (``build_into(None)``)."""
    if key is not None and est_bytes <= cache_budget():
        lod = cache_get(key, opener)
        if lod is not None:
            if on_box is not None:
                on_box((lod.lo.min(0), lod.hi.max(0)))
            return lod, True
        tmp = None
        try:
            tmp = cache_tmp()
            build_into(tmp)
            return cache_put(key, tmp, opener), False
        except OSError as e:
            import logging

            logging.getLogger(__name__).warning("LOD cache unusable (%s): building in the scratch folder", e)
        finally:
            if tmp is not None:
                shutil.rmtree(tmp, ignore_errors=True)
    return build_into(None), False


def _make_points(points, radius, attrs, progress, cancel, on_box):
    """(PointLOD, came from the cache): the LOD cache's copy when it has one, else built (and kept there)."""
    attrs = attrs or {}
    key = content_key("points", points, radius, *[x for k in sorted(attrs) for x in (k, attrs[k])],
                      cancel=cancel) if cache_enabled() else None
    r = _scale_radius(attrs["scale"]) if isinstance(radius, str) and radius == SCALE_RADIUS else radius
    est = len(points) * (40 + sum(4 * _width(v) for v in attrs.values()))

    def build_into(folder):
        return build(points, r, folder=folder, progress=progress, cancel=cancel, on_box=on_box, attrs=attrs,
                     _open=folder is None)

    return cached(key, est, build_into, open_lod, on_box)


def _view_key(*parts) -> tuple[tuple, list]:
    """(key, arrays): arrays by their buffer (pointer, shape, strides, dtype), other parts by value. A hit also
    needs every array's root to be the very one keyed (a freed buffer's address can come back)."""
    key, arrays = [], []
    for x in parts:
        if x is None or isinstance(x, str):
            key.append(x)
        elif not np.ndim(x):
            key.append(float(x))
        else:
            a = np.asarray(x)
            key.append((a.__array_interface__["data"][0], a.shape, a.strides, a.dtype.str))
            arrays.append(a)
    return tuple(key), arrays


def view(points: np.ndarray, radius=0.0, attrs: dict | None = None) -> View:
    """The background build for this array, started once per array buffer: the same points ask again (a
    frame change, a re-cook that reused the result) and get the same View. Views of freed arrays are
    dropped, and only the KEEP_VIEWS most recently asked-for finished views are kept. A LOD built before
    (this session or an earlier one, same content) comes from the LOD cache instead of being built."""
    a = np.asarray(points)
    attrs = attrs or {}
    return _view(*_view_key("points", a, radius, *[x for k in sorted(attrs) for x in (k, attrs[k])]),
                 lambda: View(a, radius, attrs))


def _view(key: tuple, arrays: list, start) -> View:
    roots = [_root_array(a) for a in arrays]
    with _views_lock:
        for k in [k for k, (refs, v) in _views.items()
                  if any(r() is None for r in refs) or isinstance(v.error, Cancelled)]:
            _views.pop(k)[1].cancel()
        hit = _views.get(key)
        if hit is not None and all(r() is root for r, root in zip(hit[0], roots, strict=True)):
            hit[1].used = time.monotonic()
            return hit[1]
        v = start()
        _views[key] = ([weakref.ref(r) for r in roots], v)
        done = sorted((v.used, k) for k, (_, v) in _views.items() if v.done)
        for _, k in done[:max(0, len(done) - KEEP_VIEWS)]:
            _views.pop(k)
        return v


def keep_only(wanted) -> int:
    """Cancel every unfinished build not in ``wanted`` (the viewport's current display and templates), so
    scrubbing through frames of a changing huge cloud never queues a build per frame. How many it cancelled."""
    keep = {id(v) for v in wanted if v is not None}
    n = 0
    with _views_lock:
        for k, (_, v) in list(_views.items()):
            if not v.done and id(v) not in keep:
                v.cancel()
                _views.pop(k)
                n += 1
    return n


def forget() -> None:
    """Drop every cached view (tests)."""
    with _views_lock:
        for _, v in _views.values():
            v.cancel()
        _views.clear()


# -- Gaussian splats out of core -------------------------------------------------------------------------
# lod.SplatLOD's levels, built bucket by bucket like build(): each bucket's PointLOD (radius 3 sigma) plus what
# each node draws as (lod.splat_levels: opacity x area weighted centre and albedo, moment-matched scale/rot,
# coverage-keeping opacity, majority material and shell). Hair fibres (kind HAIR_KIND) never merge with the
# surface: they are a second stream in the sub-folder ``hair``. File names agreed with the renderer.
SPLAT_KIND = "splats"
SPLAT_FILES = {"center": "f32", "scale": "f32", "rot": "f32", "opacity": "f32", "Cd": "f16", "material": "i32",
               "shell": "u8"}
HAIR_FOLDER = "hair"
# measured peak RAM of one splat bucket per splat: numpy levels (float64 covariances, majority) / compiled levels
SPLAT_BYTES_PER_ROW = 900
SPLAT_BYTES_PER_ROW_NATIVE = 300


class SplatStream:
    """A streamed splat LOD: ``surface`` and ``hair`` (each a PointLOD whose levels carry SPLAT_FILES as
    ``attrs``, or None when there are none), and ``folder``. ``gather(sel)`` gives every attribute of a
    selection's nodes (the same dict as ``SplatLOD.surface.gather``, ``color`` as float32)."""

    def __init__(self, folder: Path, surface: PointLOD | None, hair: PointLOD | None):
        self.folder, self.surface, self.hair = folder, surface, hair

    @staticmethod
    def gather(sel) -> dict:
        out = sel.gather_attrs(list(SPLAT_FILES))
        out["color"] = np.asarray(out.pop("Cd"), np.float32)
        for k in ("opacity", "material", "shell"):  # one value per node, as SplatLOD gives them
            out[k] = np.asarray(out[k]).reshape(-1).astype(np.float32 if k == "opacity" else np.int32)
        return out


def _rows_of(a, ids):
    return a if ids is None else _Rows(a, ids)


def _split_hair(kind, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(surface rows, hair rows) of a per-splat kind, rising, read span by span (spilled when big)."""
    from .lod import HAIR_KIND

    nh: dict[int, tuple[int, int]] = {}  # span start -> (span end, hair in it): the spans rows.run really used

    def count(a: int, b: int) -> None:
        nh[a] = (b, int((np.asarray(kind[a:b]) == HAIR_KIND).sum()))

    rows.run(count, n)
    off: dict[int, tuple[int, int]] = {}  # span start -> (first hair slot, first surface slot)
    th = ts = 0
    for a in sorted(nh):
        off[a] = (th, ts)
        b, h = nh[a]
        th, ts = th + h, ts + (b - a - h)
    surf, hair = spill.empty(ts, np.int64), spill.empty(th, np.int64)

    def fill(a: int, b: int) -> None:
        h = np.asarray(kind[a:b]) == HAIR_KIND
        r = np.arange(a, b, dtype=np.int64)
        x, y = off[a]
        hair[x:x + int(h.sum())] = r[h]
        surf[y:y + int((~h).sum())] = r[~h]

    rows.run(fill, n)
    return surf, hair


def build_splats(points, scale, rot, color, opacity, material=None, shell=None, kind=None,
                 chunk: int | None = None, folder: str | Path | None = None, per_bucket: int | None = None,
                 progress=None, cancel: threading.Event | None = None, _open: bool = True) -> SplatStream | None:
    """lod.SplatLOD of n splats, out of core, into ``folder`` (default a scratch folder removed when the result
    is freed): ``points`` (n, 3), ``scale`` (n, 3) sigma, ``rot`` (n, 4) wxyz, ``color`` (n, w) albedo,
    ``opacity`` (n,), ``material``/``shell``/``kind`` (n,) ints. Any of them may be spilled maps bigger than RAM.
    The folder is an ``orrunfx.stream/1`` folder with meta ``kind`` "splats"; hair splats go to ``hair/``.
    ``progress(done, total)`` counts buckets of both; ``cancel`` stops between buckets."""
    from .chunks import CHUNK

    chunk = CHUNK if chunk is None else int(chunk)
    n = len(points)
    if n == 0:
        raise ValueError("no splats")
    src = {"scale": scale, "rot": rot, "Cd": color, "opacity": opacity, "material": material, "shell": shell}
    for k, v in src.items():
        if v is not None and len(v) != n:
            raise ValueError(f"{k} needs one row per splat ({n}), got {len(v)}")
    for k in ("material", "shell"):
        if src[k] is None:
            src[k] = np.broadcast_to(np.int64(0), (n,))
    widths = {"center": 3, "scale": 3, "rot": 4, "opacity": 1, "Cd": _width(color), "material": 1, "shell": 1}
    per_bucket = per_bucket or max(1, bucket_rows() // 4)
    scratch = folder is None
    folder = Path(folder) if folder is not None else _scratch_folder()
    folder.mkdir(parents=True, exist_ok=True)
    try:
        surf, hair = (None, None) if kind is None else _split_hair(kind, n)
        parts = [(folder, surf)] + ([(folder / HAIR_FOLDER, hair)] if hair is not None and len(hair) else [])
        # bucket both parts first, so progress knows the total
        groups = [group(_rows_of(points, ids), per_bucket) if ids is None or len(ids) else None for _, ids in parts]
        total = sum(len(g[1]) - 1 for g in groups if g is not None)
        # hair first, so the root meta.json (the commit of the whole stream) is the last file written
        done = [0, total]
        for (sub, ids), grp in reversed(list(zip(parts, groups, strict=True))):
            sub.mkdir(parents=True, exist_ok=True)
            extra = {"kind": SPLAT_KIND, "hair": HAIR_FOLDER if sub == folder and len(parts) > 1 else None}
            m = n if ids is None else len(ids)
            w = _Writer(sub, m, widths, SPLAT_FILES, extra)
            try:
                if m:
                    _fill_splats(w, src, points, ids, grp, chunk, progress, cancel, done)
            except BaseException:
                w.abort()
                raise
            if m:
                box = (np.concatenate(w.lo).min(0), np.concatenate(w.hi).max(0))
            else:
                box = (np.zeros(3), np.zeros(3))
            w.close(chunk, box)
    except BaseException:
        if scratch:
            shutil.rmtree(folder, ignore_errors=True)
        raise
    if not _open:
        return None
    out = open_splats(folder)
    if scratch:
        weakref.finalize(out, _remove_later, str(folder))
    return out


def _fill_splats(w: _Writer, src: dict, points, ids, grp, chunk: int, progress, cancel, done) -> None:
    from .lod import native_splat_levels, splat_levels, splat_radius

    idx, starts, _ = grp
    nb = len(starts) - 1
    if cancel is not None and cancel.is_set():
        raise Cancelled("streamed splat LOD build cancelled")

    def make(j: int):
        a, b = int(starts[j]), int(starts[j + 1])
        rows_ = np.asarray(idx[a:b])
        if ids is not None:
            rows_ = np.asarray(ids[rows_])  # positions in the part -> source rows (both rise)
        p = np.asarray(points[rows_], dtype=np.float32)
        at = {k: np.asarray(v[rows_]) for k, v in src.items()}
        at["color"] = at.pop("Cd")
        lod = PointLOD.build(p, splat_radius(at["scale"]), chunk)
        lv = splat_levels(lod, p, at)
        for d in lv:
            d["Cd"] = d.pop("color")
        return rows_, a, lod, lv

    todo = [j for j in range(nb) if starts[j + 1] > starts[j]]
    biggest = int(np.diff(starts).max()) if nb else 1
    probe = {k: np.asarray(v[:1]) for k, v in src.items()}  # dtypes and widths only
    probe["color"] = probe.pop("Cd")
    fast = native_splat_levels(np.asarray(points[:1], np.float32), probe)
    nw = _workers(biggest, SPLAT_BYTES_PER_ROW_NATIVE if fast else SPLAT_BYTES_PER_ROW)
    with ThreadPoolExecutor(max_workers=nw) as pool:
        futs = {}
        try:
            for i, j in enumerate(todo):
                for jj in todo[i:i + nw + 1]:
                    if jj not in futs:
                        futs[jj] = pool.submit(make, jj)
                if cancel is not None and cancel.is_set():
                    raise Cancelled("streamed splat LOD build cancelled")
                w.add(*futs.pop(j).result())
                done[0] += 1
                if progress is not None:
                    progress(done[0], done[1])
        finally:
            for f in futs.values():
                f.cancel()


def open_splats(folder: str | Path) -> SplatStream:
    """A streamed splat LOD saved in ``folder`` (levels memory mapped)."""
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    if meta.get("kind") != SPLAT_KIND:
        raise ValueError(f"{folder}: not a streamed splat folder")
    surface = open_lod(folder, meta) if meta["n"] else None
    hair = open_lod(folder / meta["hair"]) if meta.get("hair") else None
    return SplatStream(folder, surface, hair)


def make_splats(points, scale, rot, color, opacity, material=None, shell=None, kind=None, progress=None,
                cancel: threading.Event | None = None) -> tuple[SplatStream, bool]:
    """(SplatStream, came from the cache): the LOD cache's copy when it has one, else built and kept there."""
    parts = [points, scale, rot, color, opacity, material, shell, kind]
    key = content_key(SPLAT_KIND, *parts, cancel=cancel) if cache_enabled() else None
    est = len(points) * 2 * (40 + 4 * (3 + 3 + 4 + 1 + 1) + 2 * _width(color) + 1)

    def build_into(folder):
        return build_splats(*parts, folder=folder, progress=progress, cancel=cancel, _open=folder is None)

    return cached(key, est, build_into, open_splats)
