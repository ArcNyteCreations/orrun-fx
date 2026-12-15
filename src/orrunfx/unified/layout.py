# SPDX-License-Identifier: GPL-3.0-or-later
"""The runtime brick index every reader shares (docs/BRICK_LAYOUT.md): numpy reference.

A brick store on disk (stream/1, ``bricks.save``) keeps each level's bricks sorted by Morton key. Readers used to
find a brick by binary search over those keys, once per level, written separately in GLSL, Warp, numpy and Rust.
This index replaces those searches with a page-table walk that is the same in every language:

* ``top`` (u32, one entry per brick of the top level's grid ``top0 .. top0 + dims - 1``, x fastest): the row of
  that top-level brick, or NONE.
* ``child[l]`` for each level l >= 1 (u32, (n_l, 8)): the rows of a brick's 8 children at level l - 1, child
  ``k = dx | dy << 1 | dz << 2`` at ``2 * coord + (dx, dy, dz)``, or NONE. Every brick below the top has its
  parent stored (the build keeps only children of kept bricks), so a walk from the top reaches every brick.
* sharp-edge records (level 0): ``edge_slot`` (u32, n_0) is NONE or the brick's slot; ``edge_bits`` (u32,
  (slots, 16)) is a 512-bit mask of the brick's cells that have a record; ``edge_first`` (u32, slots) is the
  first record of the slot. A cell's record is ``edge_first[s] + popcount(mask bits below the cell)``, its row
  in ``edge_cell``/``edge_planes``.

``find(level, coord)`` walks top -> level and returns the row, or NONE with the level the walk stopped at (the
finest stored ancestor: the level to read instead, since a brick missing at level l holds no surface there).
The compiled core builds the same arrays (``brick_index``, same bits); ``golden`` writes the vectors that the
GLSL, Warp, numpy and Rust readers check themselves against (tests/data/unified/brick-layout).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core import native

NONE = np.uint32(0xFFFFFFFF)
EDGE_WORDS = 16  # 512 cells / 32 bits


@dataclass
class BrickIndex:
    top0: np.ndarray  # (3,) int64: first brick of the top grid
    dims: np.ndarray  # (3,) int64: top grid size
    top: np.ndarray  # (dims.prod(),) uint32
    child: list[np.ndarray]  # child[l] (n_l, 8) uint32 for l >= 1; child[0] is empty (0, 8)
    edge_slot: np.ndarray  # (n_0,) uint32
    edge_bits: np.ndarray  # (slots, 16) uint32
    edge_first: np.ndarray  # (slots,) uint32

    @property
    def levels(self) -> int:
        return len(self.child)

    def nbytes(self) -> int:
        return int(self.top.nbytes + sum(c.nbytes for c in self.child) + self.edge_slot.nbytes
                   + self.edge_bits.nbytes + self.edge_first.nbytes)

    def find(self, level: int, coord) -> tuple[np.ndarray, np.ndarray]:
        """Rows of bricks ``coord`` (m, 3) at ``level`` (NONE where absent) and the level each walk ended at
        (``level`` where found; the finest stored ancestor's level, or ``levels`` past the top grid)."""
        c = np.asarray(coord, np.int64).reshape(-1, 3)
        top = self.levels - 1
        ct = c >> (top - level)
        rel = ct - self.top0
        inside = ((rel >= 0) & (rel < self.dims)).all(1)
        rel = np.where(inside[:, None], rel, 0)
        row = np.where(inside, self.top[(rel[:, 2] * self.dims[1] + rel[:, 1]) * self.dims[0] + rel[:, 0]], NONE)
        at = np.where(row != NONE, top, self.levels).astype(np.int64)
        for m in range(top, level, -1):
            sh = m - 1 - level
            k = ((c[:, 0] >> sh) & 1) | (((c[:, 1] >> sh) & 1) << 1) | (((c[:, 2] >> sh) & 1) << 2)
            live = row != NONE
            nxt = np.full(len(c), NONE, np.uint32)
            if live.any():
                nxt[live] = self.child[m][row[live].astype(np.int64), k[live]]
            at = np.where(live & (nxt != NONE), m - 1, at)
            row = nxt
        return row.astype(np.uint32), at

    def edge_record(self, brick: np.ndarray, cell: np.ndarray) -> np.ndarray:
        """Record row of local cell ``cell`` (0..511, ``z*64 + y*8 + x``) of level-0 bricks ``brick``, or NONE."""
        b = np.asarray(brick, np.int64)
        j = np.asarray(cell, np.int64)
        ok = (b >= 0) & (b < len(self.edge_slot))
        s = np.where(ok, self.edge_slot[np.where(ok, b, 0)], NONE)
        has = s != NONE
        out = np.full(len(b), NONE, np.uint32)
        if not has.any():
            return out
        si = s[has].astype(np.int64)
        jj = j[has]
        words = self.edge_bits[si]  # (k, 16)
        w = jj >> 5
        bit = (words[np.arange(len(si)), w] >> (jj & 31).astype(np.uint32)) & 1
        below = np.zeros(len(si), np.int64)
        for q in range(EDGE_WORDS):
            full = _popcount(words[:, q])
            part = _popcount(words[:, q] & ((np.uint64(1) << (jj & 31).astype(np.uint64)) - 1).astype(np.uint32))
            below += np.where(q < w, full, np.where(q == w, part, 0))
        out[has] = np.where(bit == 1, self.edge_first[si].astype(np.int64) + below, NONE).astype(np.uint32)
        return out


def _popcount(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.uint32).astype(np.int64)
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F
    return ((x * 0x01010101) & 0xFFFFFFFF) >> 24


def _top_grid(store) -> tuple[np.ndarray, np.ndarray]:
    if not store.levels:
        raise ValueError("a brick store with no levels (an assembly of instances only) has no brick index")
    T = store.levels[-1]
    if store.dense_top and any(store.top):
        return np.asarray(store.top0, np.int64), np.asarray(store.top, np.int64)
    c = np.asarray(T.coord, np.int64)
    if not len(c):
        return np.zeros(3, np.int64), np.ones(3, np.int64)
    return c.min(0), c.max(0) - c.min(0) + 1


def build_np(coords: list[np.ndarray], top0, dims, edge_cell: np.ndarray) -> BrickIndex:
    """numpy twin of the core's ``brick_index``: the index of levels with brick coords ``coords`` (each sorted by
    Morton key, as stored), top grid ``top0``/``dims`` and sorted level-0 ``edge_cell`` ids."""
    top0 = np.asarray(top0, np.int64)
    dims = np.asarray(dims, np.int64)
    L = len(coords)
    ct = np.asarray(coords[-1], np.int64).reshape(-1, 3)
    rel = ct - top0
    if len(ct) and not ((rel >= 0) & (rel < dims)).all():
        raise ValueError("a top-level brick lies outside the top grid")
    top = np.full(int(dims.prod()), NONE, np.uint32)
    top[(rel[:, 2] * dims[1] + rel[:, 1]) * dims[0] + rel[:, 0]] = np.arange(len(ct), dtype=np.uint32)
    child = [np.zeros((0, 8), np.uint32)]
    for lv in range(1, L):
        pc = np.asarray(coords[lv], np.int64).reshape(-1, 3)
        kc = np.asarray(coords[lv - 1], np.int64).reshape(-1, 3)
        ch = np.full((len(pc), 8), NONE, np.uint32)
        if len(kc):
            from .bricks import morton

            pk = morton(pc)
            par = morton(kc >> 1)
            pi = np.searchsorted(pk, par)
            pi = np.minimum(pi, max(len(pk) - 1, 0))
            if not len(pk) or not (pk[pi] == par).all():
                raise ValueError(f"a level-{lv - 1} brick has no parent at level {lv}")
            k = (kc[:, 0] & 1) | ((kc[:, 1] & 1) << 1) | ((kc[:, 2] & 1) << 2)
            ch[pi, k] = np.arange(len(kc), dtype=np.uint32)
        child.append(ch)
    n0 = len(coords[0])
    cid = np.asarray(edge_cell, np.int64)
    b = cid >> 9
    if len(cid) and ((b >= n0).any() or (np.diff(cid) <= 0).any()):
        raise ValueError("edge cells must be sorted, unique and inside level 0")
    ub, first = np.unique(b, return_index=True)
    slot = np.full(n0, NONE, np.uint32)
    slot[ub] = np.arange(len(ub), dtype=np.uint32)
    bits = np.zeros((len(ub), EDGE_WORDS), np.uint32)
    if len(cid):
        s = np.searchsorted(ub, b)
        j = cid & 511
        np.bitwise_or.at(bits, (s, j >> 5), (np.uint32(1) << (j & 31).astype(np.uint32)).astype(np.uint32))
    return BrickIndex(top0, dims, top, child, slot, bits, first.astype(np.uint32))


def index(store, use_native: bool | None = None) -> BrickIndex:
    """The runtime index of a brick store (built by the compiled core when it has ``brick_index``)."""
    top0, dims = _top_grid(store)
    coords = [np.ascontiguousarray(L.coord, np.int32) for L in store.levels]
    edges = np.ascontiguousarray(store.levels[0].edge_cell if store.levels else np.zeros(0), np.uint32)
    if native.wants("brick_index", use_native):
        core = native._core
        assert core is not None
        top, child, slot, bits, first = core.brick_index(coords, [int(x) for x in top0], [int(x) for x in dims], edges)
        return BrickIndex(top0, dims, top, [np.zeros((0, 8), np.uint32)] + list(child), slot, bits, first)
    return build_np(coords, top0, dims, edges)


def lookup(store, level: int, query, cells, use_native: bool | None = None):
    """Rows and stop levels of bricks ``query`` (m, 3) at ``level``, and the sharp-edge record of each (level-0
    brick row, local cell) in ``cells`` (k, 2): the walk every reader implements (the core's ``brick_find``)."""
    q = np.ascontiguousarray(query, np.int64).reshape(-1, 3)
    ce = np.ascontiguousarray(cells, np.int64).reshape(-1, 2)
    if native.wants("brick_find", use_native):
        top0, dims = _top_grid(store)
        coords = [np.ascontiguousarray(L.coord, np.int32) for L in store.levels]
        edges = np.ascontiguousarray(store.levels[0].edge_cell, np.uint32)
        core = native._core
        assert core is not None
        return core.brick_find(coords, [int(x) for x in top0], [int(x) for x in dims], edges, int(level), q, ce)
    ix = index(store, use_native=False)
    rows, at = ix.find(level, q)
    ok = (ce[:, 1] >= 0) & (ce[:, 1] < 512)
    rec = np.where(ok, ix.edge_record(ce[:, 0], np.clip(ce[:, 1], 0, 511)), NONE).astype(np.uint32)
    return rows, at, rec


GOLDEN_STORE = "golden-bricks/assembly/refs/00"  # under tests/data/unified: the U1 golden object (sharp edges)


def golden_queries(store, seed: int = 0) -> dict:
    """The queries every reader answers: per level every stored brick, its 26 neighbours' worth of offsets and
    some far coords; every edge cell and random cells; the level-0 and level-1 aprons."""
    rng = np.random.default_rng(seed)
    out = {}
    offs = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)], np.int64)
    for lv, L in enumerate(store.levels):
        c = np.asarray(L.coord, np.int64)
        q = (c[:, None, :] + offs[None]).reshape(-1, 3)
        far = rng.integers(-3, int(c.max()) + 4 if len(c) else 4, (64, 3))
        out[f"q{lv}"] = np.concatenate([q, far, [[1 << 20, 0, 0]]])
    L0 = store.levels[0]
    ec = np.asarray(L0.edge_cell, np.int64)
    rnd = np.stack([rng.integers(0, max(len(L0), 1), 512), rng.integers(0, 512, 512)], 1)
    out["cells"] = np.concatenate([np.stack([ec >> 9, ec & 511], 1), rnd, [[len(L0), 0], [-1, 3]]])
    return out


def golden(store, use_native: bool | None = False) -> dict:
    """What a reader must return for ``golden_queries(store)``: rows and stop levels per level, edge records, the
    index arrays themselves and the aprons (tests/data/unified/brick-layout/expected.npz)."""
    from . import bricks as B

    q = golden_queries(store)
    out = dict(q)
    ix = index(store, use_native)
    out.update(top0=ix.top0, dims=ix.dims, top=ix.top, edge_slot=ix.edge_slot, edge_bits=ix.edge_bits,
               edge_first=ix.edge_first)
    for lv in range(len(store.levels)):
        if lv:
            out[f"child{lv}"] = ix.child[lv]
        out[f"row{lv}"], out[f"at{lv}"], rec = lookup(store, lv, q[f"q{lv}"], q["cells"], use_native)
    out["record"] = rec
    for lv in range(min(2, len(store.levels))):
        out[f"apron{lv}"] = B.apron(store, lv, use_native)
    return out


def main(argv: list[str] | None = None) -> int:
    """``python -m orrunfx.unified.layout OUT``: write the golden vectors for the layout readers."""
    import argparse
    from pathlib import Path

    from . import bricks as B

    ap = argparse.ArgumentParser(prog="python -m orrunfx.unified.layout", description=main.__doc__)
    ap.add_argument("out", help="folder to write expected.npz into")
    a = ap.parse_args(argv)
    root = Path(__file__).resolve().parents[3] / "tests" / "data" / "unified"
    data = golden(B.open_store(root / GOLDEN_STORE), use_native=False)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "expected.npz", "wb") as fh:
        np.savez_compressed(fh, allow_pickle=False, **{k: np.asarray(v) for k, v in data.items()})
    print(out / "expected.npz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
