# SPDX-License-Identifier: GPL-3.0-or-later
"""Copy-on-write generations of a brick store's shape, and edits on the bricks they dirty (docs/BRICK_EDITS.md).

A ``BrickGen`` is one immutable version of a store's shape: its grid and, per level, a page table of canonical
chunks (the bricks whose Morton key shares ``key >> CHUNK_SHIFT``), each holding sorted keys and one page per
brick (512 u8 distances, then at level 0 its sharp-edge records: u16 local cell + the 10 plane bytes). An edit
returns a new generation that shares every chunk and page it did not change, so undo steps, the node cache and
the GPU uploader can all hold generations at once at the cost of the pages that differ.

This module is the numpy twin of ``orrunfx_core.BrickGen`` (same bits: pages, dirty lists, hashes and byte
counts); ``new_gen`` picks the compiled one when the wheel has it (``native.wants("BrickGen")``).
"""

from __future__ import annotations

import hashlib
import struct
import weakref

import numpy as np

from ..core import native
from . import bricks as B

CHUNK_SHIFT = 9  # a chunk holds the bricks of one 8^3-brick block (Morton keys sharing key >> 9)
ENTRY_BYTES = 16  # page-table bytes per brick in a chunk (key + page pointer), for undo memory
PAGE = 512
EDGE_REC = 2 + B.EDGE_BYTES  # u16 local cell + planes
HASH_TAG = b"orrunfx-bricks-gen/1"
BRUSHES = ("sphere", "box", "capsule")
EDIT_OPS = ("union", "subtract", "intersect", "offset")
MAX_TOP = 1 << 22  # top-level bricks an edit may reach or grow the dense top grid to
TOO_FAR = "the brush reaches too far for this object (over 4M top-level bricks)"


# -- keys ---------------------------------------------------------------------------------------------------------
def _compact(v: np.ndarray) -> np.ndarray:
    v = v & np.uint64(0x1249_2492_4924_9249)
    v = (v | (v >> np.uint64(2))) & np.uint64(0x10C3_0C30_C30C_30C3)
    v = (v | (v >> np.uint64(4))) & np.uint64(0x100F_00F0_0F00_F00F)
    v = (v | (v >> np.uint64(8))) & np.uint64(0x1F_0000_FF00_00FF)
    v = (v | (v >> np.uint64(16))) & np.uint64(0x1F_0000_0000_FFFF)
    return (v | (v >> np.uint64(32))) & np.uint64(0x1F_FFFF)


def unmorton(k: np.ndarray) -> np.ndarray:
    """Brick coords (n, 3) int64 of Morton keys (inverse of ``bricks.morton``)."""
    k = np.asarray(k, np.uint64)
    return np.stack([_compact(k), _compact(k >> np.uint64(1)), _compact(k >> np.uint64(2))], -1).astype(np.int64)


# -- chunks -------------------------------------------------------------------------------------------------------
class Chunk:
    """Immutable: sorted keys (uint64) and one page (bytes) per key. Its digest is computed once."""

    __slots__ = ("_digest", "keys", "pages")

    def __init__(self, keys: np.ndarray, pages: tuple):
        self.keys = np.asarray(keys, np.uint64)
        self.keys.setflags(write=False)
        self.pages = tuple(pages)
        self._digest: bytes | None = None

    def raw(self) -> bytes:
        """The chunk as stored on disk (and hashed): u64 count, keys, u32 page lengths, pages."""
        return b"".join([struct.pack("<Q", len(self.keys)), self.keys.astype("<u8").tobytes(),
                         np.array([len(p) for p in self.pages], "<u4").tobytes(), *self.pages])

    def digest(self) -> bytes:
        if self._digest is None:
            self._digest = hashlib.sha256(self.raw()).digest()
        return self._digest

    @classmethod
    def from_raw(cls, raw: bytes, cid: int) -> Chunk:
        if len(raw) < 8:
            raise ValueError("a brick chunk is cut short")
        (n,) = struct.unpack_from("<Q", raw)
        if n == 0 or len(raw) < 8 + 12 * n:
            raise ValueError("a brick chunk is cut short")
        keys = np.frombuffer(raw, "<u8", n, 8).astype(np.uint64)
        lens = np.frombuffer(raw, "<u4", n, 8 + 8 * n).astype(np.int64)
        if (lens < PAGE).any() or ((lens - PAGE) % EDGE_REC).any() or 8 + 12 * n + int(lens.sum()) != len(raw):
            raise ValueError("a brick chunk's pages do not add up")
        if (keys[1:] <= keys[:-1]).any() or ((keys >> np.uint64(CHUNK_SHIFT)) != np.uint64(cid)).any():
            raise ValueError("a brick chunk's keys are out of order or outside the chunk")
        if (keys >= np.uint64(1 << 63)).any():
            raise ValueError("a brick chunk's keys are out of range")
        ends = 8 + 12 * n + np.cumsum(lens)
        pages = tuple(raw[e - ln:e] for e, ln in zip(ends.tolist(), lens.tolist(), strict=True))
        return cls(keys, pages)


class Grid:
    """A generation's grid (``BrickStore``'s fields that place its bricks)."""

    __slots__ = ("band", "cell", "dense_top", "edge_angle", "levels", "lipschitz", "origin", "top", "top0")

    def __init__(self, origin, cell, band, lipschitz, dense_top, top0, top, levels, edge_angle):
        self.origin = tuple(float(x) for x in origin)
        self.cell, self.band, self.lipschitz = float(cell), float(band), float(lipschitz)
        self.dense_top = bool(dense_top)
        self.top0, self.top = tuple(int(x) for x in top0), tuple(int(x) for x in top)
        self.levels = int(levels)
        self.edge_angle = None if edge_angle is None else float(edge_angle)

    def header(self) -> bytes:
        return HASH_TAG + struct.pack("<3d4dB3q3qI", *self.origin, self.cell, self.band, self.lipschitz,
                                      -1.0 if self.edge_angle is None else self.edge_angle, self.dense_top,
                                      *self.top0, *self.top, self.levels)

    def cell_at(self, lv: int) -> float:
        return self.cell * (1 << lv)


# -- brushes ------------------------------------------------------------------------------------------------------
def _len3(x, y, z):
    return np.sqrt((x * x + y * y) + z * z)


def brush_distance(brush: dict, p: np.ndarray) -> np.ndarray:
    """Signed distance (f64) of an analytic brush at points (m, 3), the same arithmetic as the Rust core."""
    p = np.asarray(p, np.float64)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    k = brush["kind"]
    if k == "sphere":
        c = brush["centre"]
        return _len3(x - c[0], y - c[1], z - c[2]) - float(brush["radius"])
    if k == "box":
        c, h, r = brush["centre"], brush["half"], float(brush.get("round", 0.0))
        qx, qy, qz = (np.abs(x - c[0]) - (h[0] - r), np.abs(y - c[1]) - (h[1] - r), np.abs(z - c[2]) - (h[2] - r))
        out = _len3(np.maximum(qx, 0.0), np.maximum(qy, 0.0), np.maximum(qz, 0.0))
        return out + np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0.0) - r
    if k == "capsule":
        return _segment(brush, x, y, z) - float(brush["radius"])
    raise ValueError(f"brush kind must be one of {BRUSHES}, got {k!r}")


def _segment(brush, x, y, z):
    a, b = brush["a"], brush["b"]
    bx, by, bz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    px, py, pz = x - a[0], y - a[1], z - a[2]
    bb = (bx * bx + by * by) + bz * bz
    h = np.clip(((px * bx + py * by) + pz * bz) / bb, 0.0, 1.0) if bb > 0 else np.zeros_like(x)
    return _len3(px - bx * h, py - by * h, pz - bz * h)


def brush_falloff(brush: dict, p: np.ndarray) -> np.ndarray:
    """Sculpt dab weight 0..1: smoothstep of 1 - (distance to the centre or segment) / radius."""
    p = np.asarray(p, np.float64)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    if brush["kind"] == "sphere":
        c = brush["centre"]
        r = _len3(x - c[0], y - c[1], z - c[2])
    elif brush["kind"] == "capsule":
        r = _segment(brush, x, y, z)
    else:
        raise ValueError("a sculpt dab (offset) needs a sphere or capsule brush")
    t = np.clip(1.0 - r / float(brush["radius"]), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def brush_box(brush: dict) -> tuple[np.ndarray, np.ndarray]:
    k = brush["kind"]
    if k == "sphere":
        c, r = np.asarray(brush["centre"], np.float64), float(brush["radius"])
        return c - r, c + r
    if k == "box":
        c, h = np.asarray(brush["centre"], np.float64), np.asarray(brush["half"], np.float64)
        return c - h, c + h
    if k == "capsule":
        a, b, r = np.asarray(brush["a"], np.float64), np.asarray(brush["b"], np.float64), float(brush["radius"])
        return np.minimum(a, b) - r, np.maximum(a, b) + r
    raise ValueError(f"brush kind must be one of {BRUSHES}, got {k!r}")


def check_brush(brush: dict) -> dict:
    """A brush with plain float fields; refuses unknown kinds and bad sizes."""
    k = brush.get("kind")
    if k not in BRUSHES:
        raise ValueError(f"brush kind must be one of {BRUSHES}, got {k!r}")
    out: dict = {"kind": k}
    for f in {"sphere": ("centre",), "box": ("centre", "half"), "capsule": ("a", "b")}[k]:
        v = [float(x) for x in brush[f]]
        if len(v) != 3 or not np.isfinite(v).all():
            raise ValueError(f"brush {f} must be 3 finite numbers")
        out[f] = tuple(v)
    if k == "box":
        if min(out["half"]) <= 0:
            raise ValueError("box half sizes must be positive")
        out["round"] = float(brush.get("round", 0.0))
        if not 0 <= out["round"] <= min(out["half"]):
            raise ValueError("box round must be between 0 and its smallest half size")
    else:
        out["radius"] = float(brush["radius"])
        if not (out["radius"] > 0 and np.isfinite(out["radius"])):
            raise ValueError("brush radius must be positive")
    return out


def _combine(op: str, d: np.ndarray, p: np.ndarray, brush: dict, blend: float, strength: float) -> np.ndarray:
    if op == "offset":
        return d - strength * brush_falloff(brush, p)
    e = brush_distance(brush, p)
    k = blend
    if op == "union":
        return B._smin(d, e, k) if k > 0 else np.minimum(d, e)
    if op == "subtract":
        return -B._smin(-d, e, k) if k > 0 else np.maximum(d, -e)
    if op == "intersect":
        return -B._smin(-d, -e, k) if k > 0 else np.maximum(d, e)
    raise ValueError(f"edit op must be one of {EDIT_OPS}, got {op!r}")


# -- the generation -----------------------------------------------------------------------------------------------
class BrickGen:
    """One immutable version of a brick store's shape (numpy twin of ``orrunfx_core.BrickGen``)."""

    native = False

    def __init__(self, grid: Grid, levels: list[tuple[list[int], list[Chunk]]]):
        self.grid = grid
        self._levels = levels  # per level: (sorted chunk ids, chunks)
        self._hash: str | None = None

    # -- making -------------------------------------------------------------------------------------------------
    @classmethod
    def from_arrays(cls, grid: Grid, coords: list, sdf: list, edge_cell=None, edge_planes=None) -> BrickGen:
        levels = []
        for lv, (c, s) in enumerate(zip(coords, sdf, strict=True)):
            c = np.asarray(c, np.int64).reshape(-1, 3)
            s = np.ascontiguousarray(s, np.uint8).reshape(-1, PAGE)
            keys = B.morton(c)
            if len(keys) > 1 and not (keys[1:] > keys[:-1]).all():
                raise ValueError(f"level {lv}: bricks must be in Morton order without repeats")
            pages = [s[i].tobytes() for i in range(len(s))]
            if lv == 0 and edge_cell is not None and len(edge_cell):
                ec = np.asarray(edge_cell, np.uint32)
                ep = np.asarray(edge_planes, np.uint8).reshape(-1, B.EDGE_BYTES)
                bi = (ec >> 9).astype(np.int64)
                starts = np.searchsorted(bi, np.arange(len(pages)))
                ends = np.searchsorted(bi, np.arange(len(pages)), side="right")
                for i in np.nonzero(ends > starts)[0]:
                    a, b = starts[i], ends[i]
                    rec = np.zeros((b - a, EDGE_REC), np.uint8)
                    rec[:, :2] = (ec[a:b] & 511).astype("<u2").view(np.uint8).reshape(-1, 2)
                    rec[:, 2:] = ep[a:b]
                    pages[i] = pages[i] + rec.tobytes()
            levels.append(_chunked(keys, pages))
        return cls(grid, levels)

    @classmethod
    def from_store(cls, store: B.BrickStore) -> BrickGen:
        grid = Grid(store.origin, store.cell, store.band, store.lipschitz, store.dense_top, store.top0, store.top,
                    len(store.levels), store.edge_angle)
        L0 = store.levels[0] if store.levels else None
        return cls.from_arrays(grid, [L.coord for L in store.levels], [L.sdf for L in store.levels],
                               None if L0 is None else L0.edge_cell, None if L0 is None else L0.edge_planes)

    # -- reading ------------------------------------------------------------------------------------------------
    levels = property(lambda self: self.grid.levels)
    origin = property(lambda self: self.grid.origin)
    cell = property(lambda self: self.grid.cell)
    band = property(lambda self: self.grid.band)
    lipschitz = property(lambda self: self.grid.lipschitz)
    dense_top = property(lambda self: self.grid.dense_top)
    top0 = property(lambda self: self.grid.top0)
    top = property(lambda self: self.grid.top)
    edge_angle = property(lambda self: self.grid.edge_angle)

    def count(self, lv: int) -> int:
        return sum(len(c.keys) for c in self._levels[lv][1])

    def keys(self, lv: int) -> np.ndarray:
        ch = self._levels[lv][1]
        return np.concatenate([c.keys for c in ch]) if ch else np.zeros(0, np.uint64)

    def pages(self, lv: int) -> list[bytes]:
        return [p for c in self._levels[lv][1] for p in c.pages]

    def level(self, lv: int) -> tuple[np.ndarray, np.ndarray]:
        """(coords (n, 3) int32, sdf (n, 512) uint8) of a level in Morton order: the bytes a GPU uploads."""
        pages = self.pages(lv)
        sdf = np.frombuffer(b"".join(p[:PAGE] for p in pages), np.uint8).reshape(-1, PAGE).copy()
        return unmorton(self.keys(lv)).astype(np.int32), sdf

    def edges(self) -> tuple[np.ndarray, np.ndarray]:
        """Level 0's sharp-edge records as ``Level.edge_cell`` (u32 brick * 512 + cell) and ``edge_planes``."""
        cells, planes = [], []
        for i, p in enumerate(self.pages(0)):
            if len(p) > PAGE:
                rec = np.frombuffer(p[PAGE:], np.uint8).reshape(-1, EDGE_REC)
                cells.append(rec[:, :2].copy().view("<u2").reshape(-1).astype(np.uint32) + np.uint32(i * 512))
                planes.append(rec[:, 2:])
        if not cells:
            return np.zeros(0, np.uint32), np.zeros((0, B.EDGE_BYTES), np.uint8)
        return np.concatenate(cells), np.concatenate(planes)

    def hash(self) -> str:
        """Content hash ``sha256:<hex>``: the same bricks give the same hash however they were made."""
        if self._hash is None:
            h = hashlib.sha256(self.grid.header())
            for lv, (cids, chunks) in enumerate(self._levels):
                h.update(struct.pack("<IQ", lv, len(cids)))
                for cid, c in zip(cids, chunks, strict=True):
                    h.update(struct.pack("<Q", cid))
                    h.update(c.digest())
            self._hash = "sha256:" + h.hexdigest()
        return self._hash

    def nbytes(self) -> int:
        """Bytes of pages and page-table entries this generation holds (shared or not)."""
        return sum(sum(len(p) for p in c.pages) + ENTRY_BYTES * len(c.keys)
                   for _, chunks in self._levels for c in chunks)

    def bytes_alone(self, others) -> int:
        """Bytes of the chunks and pages this generation holds and none of ``others`` does (by identity)."""
        total = 0
        others = [o for o in others if o is not None and o is not self]
        for lv, (cids, chunks) in enumerate(self._levels):
            theirs = [dict(zip(*o._levels[lv], strict=True)) if lv < len(o._levels) else {} for o in others]
            for cid, c in zip(cids, chunks, strict=True):
                same = [t.get(cid) for t in theirs]
                if any(s is c for s in same):
                    continue
                total += ENTRY_BYTES * len(c.keys)
                held = {id(p) for s in same if s is not None for p in s.pages}
                total += sum(len(p) for p in c.pages if id(p) not in held)
        return total

    def chunk_list(self, lv: int) -> list[tuple[int, str]]:
        """(chunk id, sha256 hex digest) of each chunk of a level, in order: a store's manifest."""
        cids, chunks = self._levels[lv]
        return [(cid, c.digest().hex()) for cid, c in zip(cids, chunks, strict=True)]

    def chunk_bytes(self, lv: int, i: int) -> bytes:
        """Chunk ``i`` of a level as stored on disk (its digest is the sha256 of these bytes)."""
        return self._levels[lv][1][i].raw()

    @classmethod
    def from_chunks(cls, origin, cell, band, lipschitz, dense_top, top0, top, edge_angle, levels) -> BrickGen:
        """A generation from its grid and, per level, ``[(chunk id, raw bytes)]`` in order (``chunk_bytes``)."""
        out = []
        for lv in levels:
            cids = [int(c) for c, _ in lv]
            if any(b <= a for a, b in zip(cids, cids[1:], strict=False)):
                raise ValueError("brick chunks must be in order")
            out.append((cids, [Chunk.from_raw(bytes(r), c) for c, r in lv]))
        grid = Grid(origin, cell, band, lipschitz, dense_top, top0, top, len(out),
                    None if edge_angle is None or edge_angle < 0 else edge_angle)
        return cls(grid, out)

    def find_pages(self, lv: int, keys: np.ndarray) -> list:
        """The page of each key at level ``lv`` (None where absent)."""
        cids, chunks = self._levels[lv]
        out = []
        for k in np.asarray(keys, np.uint64):
            cid = int(k) >> CHUNK_SHIFT
            j = int(np.searchsorted(cids, cid))
            if j < len(cids) and cids[j] == cid:
                c = chunks[j]
                i = int(np.searchsorted(c.keys, k))
                out.append(c.pages[i] if i < len(c.keys) and c.keys[i] == k else None)
            else:
                out.append(None)
        return out

    # -- editing ------------------------------------------------------------------------------------------------
    def edit(self, brush: dict, op: str = "union", blend: float = 0.0, strength: float = 0.0,
             keep: float = B.KEEP) -> tuple[BrickGen, dict]:
        """CSG (union, subtract, intersect; ``blend`` > 0 for a smooth blend of that radius in metres) or a sculpt
        dab (offset: ``strength`` metres, positive builds up) with an analytic ``brush``, on the bricks it can
        reach. Returns the new generation and the dirty list: per level ``{"changed", "added", "removed"}``
        Morton keys (sorted uint64)."""
        brush = check_brush(brush)
        if op not in EDIT_OPS:
            raise ValueError(f"edit op must be one of {EDIT_OPS}, got {op!r}")
        blend, strength, keep = float(blend), float(strength), float(keep)
        if blend < 0 or not np.isfinite(blend) or not np.isfinite(strength):
            raise ValueError("blend must be >= 0 and strength finite")
        g = self.grid
        top = g.levels - 1
        old = to_store(self)
        far = old.far()
        lo, hi = brush_box(brush)
        new_levels: list = [None] * g.levels
        dirty: list = [None] * g.levels
        new_top0, new_top = g.top0, g.top
        present_above = np.zeros(0, np.uint64)  # new keys at level l + 1
        origin = np.asarray(g.origin, np.float64)
        for lv in range(top, -1, -1):
            cl = g.cell_at(lv)
            side = B.BRICK * cl
            pad = 0.0 if op == "offset" else g.band * cl + blend
            top_c = (1 << 21) - 1  # the Morton range
            c0 = np.clip(np.floor((lo - pad - origin) / side), 0, top_c).astype(np.int64)
            c1 = np.clip(np.floor((hi + pad - origin) / side), -1, top_c).astype(np.int64)
            okeys = self.keys(lv)
            ocoord = unmorton(okeys)
            in_box = ((ocoord >= c0) & (ocoord <= c1)).all(1) if len(okeys) else np.zeros(0, bool)
            affect = np.ones(len(okeys), bool) if op == "intersect" else in_box
            dense = lv == top and g.dense_top
            if dense:
                t0 = np.asarray(g.top0, np.int64)
                t1 = t0 + np.asarray(g.top, np.int64) - 1
                if op in ("union", "offset") and (c1 >= c0).all():  # only these can add surface outside
                    t0n, t1n = np.minimum(t0, c0), np.maximum(t1, c1)
                else:
                    t0n, t1n = t0, t1
                new_top0, new_top = tuple(int(x) for x in t0n), tuple(int(x) for x in t1n - t0n + 1)
                if np.prod(np.asarray(new_top, np.float64)) > MAX_TOP:
                    raise ValueError(TOO_FAR)
                grid = np.stack(np.meshgrid(*[np.arange(t0n[i], t1n[i] + 1) for i in range(3)], indexing="ij"),
                                -1).reshape(-1, 3)
                gk = B.morton(grid)
                was = np.isin(gk, okeys)
                gin = ((grid >= c0) & (grid <= c1)).all(1) | (op == "intersect")
                todo = grid[gin | ~was]
                stay_keys = okeys[~affect] if len(okeys) else okeys
                removed_cascade = np.zeros(0, np.uint64)
            else:
                if lv == top:
                    parent_ok = np.ones(len(okeys), bool)
                else:
                    parent_ok = np.isin(B.morton(ocoord >> 1), present_above) if len(okeys) else np.zeros(0, bool)
                removed_cascade = okeys[~parent_ok]
                stay_keys = okeys[parent_ok & ~affect]
                old_todo = ocoord[parent_ok & affect]
                if lv == top and (c1 >= c0).all() and np.prod((c1 - c0 + 1).astype(np.float64)) > MAX_TOP:
                    raise ValueError(TOO_FAR)
                if lv == top:  # a sparse top: any brick of the box
                    new_c = (np.stack(np.meshgrid(*[np.arange(c0[i], c1[i] + 1) for i in range(3)], indexing="ij"),
                                      -1).reshape(-1, 3) if (c1 >= c0).all() else np.zeros((0, 3), np.int64))
                else:
                    par = unmorton(present_above)
                    par = par[((par * 2 + 1 >= c0) & (par * 2 <= c1)).all(1)]
                    kids = (par[:, None, :] * 2 + B._CORNERS[[0, 1, 8, 9, 64, 65, 72, 73]][None]).reshape(-1, 3)
                    new_c = kids[((kids >= c0) & (kids <= c1)).all(1)]
                new_c = new_c[~np.isin(B.morton(new_c), okeys)] if len(new_c) else new_c
                todo = np.concatenate([old_todo, new_c]) if len(new_c) else old_todo
            # recompute the bricks in reach: old read, the edit, quantise, the keep rule
            out_keys, out_pages = [], []
            changed, added = [], []
            todo = np.asarray(todo, np.int64).reshape(-1, 3)
            if len(todo):
                tk = B.morton(todo)
                order = np.argsort(tk, kind="stable")
                todo, tk = todo[order], tk[order]
                oldp = dict(zip(okeys.tolist(), self.pages(lv), strict=True)) if len(okeys) else {}
                per = 4096
                for s in range(0, len(todo), per):
                    cs = todo[s:s + per]
                    cidx = (cs[:, None, :] * B.BRICK + B._CORNERS[None]).reshape(-1, 3)
                    d = old._corner_values(cidx, lv, far).astype(np.float64)
                    p = origin + cidx * cl
                    nd = _combine(op, d, p, brush, blend, strength).reshape(-1, PAGE)
                    q = old.quantise(nd, lv)
                    kept = np.ones(len(cs), bool) if dense else np.abs(nd).min(1) <= keep * cl
                    for i in range(len(cs)):
                        k = int(tk[s + i])
                        prev = oldp.get(k)
                        if not kept[i]:
                            continue
                        qb = q[i].tobytes()
                        if prev is not None and prev[:PAGE] == qb:
                            page = prev
                        else:
                            page = qb
                            (changed if prev is not None else added).append(k)
                        out_keys.append(k)
                        out_pages.append(page)
            todo_set = set(B.morton(todo).tolist()) if len(todo) else set()
            kept_set = set(out_keys)
            removed = sorted([k for k in okeys.tolist() if k in todo_set and k not in kept_set]
                             + removed_cascade.tolist())
            changes = dict(zip(out_keys, out_pages, strict=True))
            new_levels[lv] = _fork(self._levels[lv], changes, set(removed))
            present = set(stay_keys.tolist()) | kept_set
            present_above = np.asarray(sorted(present), np.uint64)
            dirty[lv] = {"changed": np.asarray(sorted(changed), np.uint64),
                         "added": np.asarray(sorted(added), np.uint64), "removed": np.asarray(removed, np.uint64)}
        grid = Grid(g.origin, g.cell, g.band, g.lipschitz, g.dense_top, new_top0, new_top, g.levels, g.edge_angle)
        return BrickGen(grid, new_levels), {"levels": dirty, "top0": new_top0, "top": new_top}


def _chunked(keys: np.ndarray, pages: list) -> tuple[list[int], list[Chunk]]:
    keys = np.asarray(keys, np.uint64)
    if not len(keys):
        return [], []
    cid = (keys >> np.uint64(CHUNK_SHIFT)).astype(np.int64)
    cuts = np.nonzero(np.diff(cid))[0] + 1
    starts = np.concatenate([[0], cuts])
    ends = np.concatenate([cuts, [len(keys)]])
    return ([int(cid[a]) for a in starts], [Chunk(keys[a:b], tuple(pages[a:b])) for a, b in zip(starts, ends, strict=True)])


def _fork(level, changes: dict, removed: set):
    """A level's page table with ``changes`` (key -> page, new or same object) written and ``removed`` taken out;
    chunks no key touches are shared."""
    cids, chunks = level
    touched: dict[int, list] = {}
    for k in list(changes) + list(removed):
        touched.setdefault(k >> CHUNK_SHIFT, []).append(k)
    out_c, out_ch = [], []
    i = 0
    tc = sorted(touched)
    j = 0
    while i < len(cids) or j < len(tc):
        if j >= len(tc) or (i < len(cids) and cids[i] < tc[j]):
            out_c.append(cids[i])
            out_ch.append(chunks[i])
            i += 1
            continue
        cid = tc[j]
        old = chunks[i] if i < len(cids) and cids[i] == cid else None
        m = dict(zip(old.keys.tolist(), old.pages, strict=True)) if old is not None else {}
        for k in touched[cid]:
            if k in removed:
                m.pop(k, None)
            else:
                m[k] = changes[k]
        if old is not None and len(m) == len(old.keys) and all(m[k] is p for k, p in
                                                                zip(old.keys.tolist(), old.pages, strict=True)):
            out_c.append(cid)
            out_ch.append(old)
        elif m:
            ks = sorted(m)
            out_c.append(cid)
            out_ch.append(Chunk(np.asarray(ks, np.uint64), tuple(m[k] for k in ks)))
        if old is not None:
            i += 1
        j += 1
    return out_c, out_ch


def to_store(gen, name: str = "") -> B.BrickStore:
    """A ``BrickStore`` holding a generation's shape (either twin): levels, sharp edges, grid."""
    st = B.BrickStore(np.array(gen.origin, np.float64), gen.cell, band=gen.band, lipschitz=gen.lipschitz,
                      dense_top=gen.dense_top, top=tuple(gen.top), top0=tuple(gen.top0), name=name,
                      edge_angle=gen.edge_angle)
    st.levels = [B.Level(*gen.level(lv)) for lv in range(gen.levels)]
    if st.levels:
        st.levels[0].edge_cell, st.levels[0].edge_planes = gen.edges()
    return st


LIVE: weakref.WeakValueDictionary = weakref.WeakValueDictionary()  # content hash -> a generation someone holds


def remember(g) -> None:
    """Let ``lookup`` find generation ``g`` by its content hash while anything (an engine, an undo step, a cache)
    holds it: how a Sculpt Layer node's cook finds the generations its ``gens`` parameter names without replaying."""
    try:
        LIVE[g.hash()] = g
    except TypeError:  # pragma: no cover - a build without weak references: the cook replays instead
        pass


def lookup(h: str):
    """A held generation by content hash, or None."""
    return LIVE.get(h)


def new_gen(store: B.BrickStore, use_native: bool | None = None):
    """A generation of ``store``'s shape: the compiled one when the wheel has it, else the numpy twin."""
    if native.wants("BrickGen", use_native):
        core = native._core
        assert core is not None
        L0 = store.levels[0] if store.levels else None
        return core.BrickGen([float(x) for x in store.origin], float(store.cell), float(store.band),
                             float(store.lipschitz), bool(store.dense_top), [int(x) for x in store.top0],
                             [int(x) for x in store.top], -1.0 if store.edge_angle is None else float(store.edge_angle),
                             [np.ascontiguousarray(L.coord, np.int32) for L in store.levels],
                             [np.ascontiguousarray(L.sdf, np.uint8) for L in store.levels],
                             np.ascontiguousarray(L0.edge_cell if L0 is not None else np.zeros(0), np.uint32),
                             np.ascontiguousarray(L0.edge_planes if L0 is not None else np.zeros((0, B.EDGE_BYTES)),
                                                  np.uint8))
    return BrickGen.from_store(store)
