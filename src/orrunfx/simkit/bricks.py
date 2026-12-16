# SPDX-License-Identifier: GPL-3.0-or-later
"""Brick stores on the sims' device (shaders/bricks.slang): the page table of docs/BRICK_LAYOUT.md, every
level's aprons as float cells and the level-0 sharp-edge records, packed once per set of stores. Kernels read
them with ``brick_query(*pc.bricks, store, p)``; ``info`` holds the BrickArrays struct (pass its address)."""

from __future__ import annotations

import struct

import numpy as np

from .prims import buffer

NONE = 0xFFFFFFFF
MAX_LEVELS = 9
STORE_DT = np.dtype([("cell", "<f4"), ("base", "<i4"), ("levels", "<i4"), ("top_base", "<i4"),
                     ("top0", "<i4", 4), ("dims", "<i4", 4), ("pad", "<i4", 4)])


def edge_records(lv) -> tuple[np.ndarray, np.ndarray]:
    """A level's sharp-edge records as the device reads them: header (count | concave << 2) and 3 planes
    (unit normal, offset in cells) per record, in edge-cell order."""
    from orrunfx.unified.bricks import EDGE_PLANES, EDGE_RANGE, oct_decode

    rec = np.asarray(getattr(lv, "edge_planes", np.zeros((0, 10))), np.uint8).reshape(-1, 1 + 3 * EDGE_PLANES)
    head = ((rec[:, 0] & 3) | (((rec[:, 0] >> 2) & 1) << 2)).astype(np.int32)
    pl = np.zeros((len(rec), EDGE_PLANES, 4), np.float32)
    for k in range(EDGE_PLANES):
        pl[:, k, :3] = oct_decode(rec[:, 1 + 3 * k:3 + 3 * k])
        pl[:, k, 3] = (rec[:, 3 + 3 * k].astype(np.float32) - 128) / np.float32(127) * np.float32(EDGE_RANGE)
    return head, pl


_FACE = np.array([(x, y, z) for z in range(9) for y in range(9) for x in range(9) if 8 in (x, y, z)], np.int64)


def apron(bs, lv: int) -> np.ndarray:
    """(n, 9, 9, 9) float32 distances [z, y, x] of level ``lv``'s bricks with the +1 corners filled in, as
    ``BrickStore.apron`` but not quantised again: a +1 corner read from a coarser level keeps its value past
    this level's band, as the CPU read (``_corner_values``) does."""
    L = bs.levels[lv]
    n = len(L)
    out = np.empty((n, 9, 9, 9), np.float32)
    out[:, :8, :8, :8] = bs.dequantise(np.asarray(L.sdf).reshape(n, 8, 8, 8), lv)
    c = (L.coord.astype(np.int64)[:, None, :] * 8 + _FACE[None]).reshape(-1, 3)
    out[:, _FACE[:, 2], _FACE[:, 1], _FACE[:, 0]] = bs._corner_values(c, lv, bs.far()).reshape(n, len(_FACE))
    return out


class SimBricks:
    """Brick stores packed for the sims. Store ``s`` of ``stores`` is index ``s`` in ``brick_query``."""

    def __init__(self, dev, stores):
        from orrunfx.unified.layout import index

        stores = list(stores)
        n0 = [len(bs.levels[0]) for bs in stores]
        rows = sum(n0)  # level-0 rows of every store first (the edge slots index them), then coarser levels
        recs = np.zeros(len(stores), STORE_DT)
        lbase = np.full((len(stores), MAX_LEVELS), -1, np.int32)
        sc = np.full((len(stores), 8), -1, np.int32)
        of = np.zeros((len(stores), 4), np.float32)
        aprons, tops, childs, slots, bits, firsts, heads, planes = [[] for _ in range(8)]
        r0 = top_n = child_rows = n_slots = n_edges = 0
        for s, bs in enumerate(stores):
            L = len(bs.levels)
            if not 1 <= L <= MAX_LEVELS:
                raise ValueError(f"a store with {L} levels (1..{MAX_LEVELS})")
            ix = index(bs)
            recs[s]["cell"], recs[s]["base"], recs[s]["levels"], recs[s]["top_base"] = bs.cell, r0, L, top_n
            recs[s]["top0"][:3], recs[s]["dims"][:3] = ix.top0, ix.dims
            corner = np.asarray(bs.origin, np.float64) + ix.top0 * (8 << (L - 1)) * bs.cell  # float32 stays exact near it
            of[s, :3], of[s, 3] = corner, bs.far()
            tops.append(ix.top)
            top_n += len(ix.top)
            for lvl in range(1, L):
                sc[s, lvl - 1] = child_rows
                childs.append(ix.child[lvl].ravel())
                child_rows += len(ix.child[lvl])
            sl = ix.edge_slot.astype(np.int64)
            slots.append(np.where(sl == NONE, NONE, sl + n_slots).astype(np.uint32))
            bits.append(ix.edge_bits.ravel())
            firsts.append((ix.edge_first.astype(np.int64) + n_edges).astype(np.uint32))
            n_slots += len(ix.edge_first)
            h, p = edge_records(bs.levels[0])
            heads.append(h)
            planes.append(p.reshape(-1, 4))
            n_edges += len(h)
            lbase[s, 0] = r0
            r0 += n0[s]
        per_store = []
        for s, bs in enumerate(stores):
            a0 = None
            for lv in range(len(bs.levels)):
                a = apron(bs, lv)
                cells = (a / np.float32(bs.cell_at(lv))).astype(np.float32).reshape(len(a), -1)
                if lv == 0:
                    a0 = cells
                else:
                    lbase[s, lv] = rows
                    per_store.append(cells)
                    rows += len(cells)
            aprons.append(a0)
        apr = np.concatenate(aprons + per_store) if rows else np.zeros((1, 729), np.float32)

        def cat(parts, dt, empty):
            parts = [np.asarray(p) for p in parts if len(p)]
            return np.ascontiguousarray(np.concatenate(parts).astype(dt)) if parts else np.asarray(empty, dt)

        self.n_rows = rows
        self.bufs = {
            "stores": buffer(dev, 0, recs),
            "top": buffer(dev, 0, cat(tops, np.uint32, [NONE])),
            "child": buffer(dev, 0, cat(childs, np.uint32, [NONE] * 8)),
            "store_child": buffer(dev, 0, sc.ravel()),
            "apron": buffer(dev, 0, np.ascontiguousarray(apr, np.float32)),
            "level_base": buffer(dev, 0, lbase.ravel()),
            "origin_far": buffer(dev, 0, of),
            "slot": buffer(dev, 0, cat(slots, np.uint32, [NONE])),
            "bits": buffer(dev, 0, cat(bits, np.uint32, [0] * 16)),
            "first": buffer(dev, 0, cat(firsts, np.uint32, [0])),
            "head": buffer(dev, 0, cat(heads, np.int32, [0])),
            "plane": buffer(dev, 0, cat(planes, np.float32, np.zeros((3, 4)))),
        }
        order = ("stores", "top", "child", "store_child", "apron", "level_base", "origin_far", "slot", "bits",
                 "first", "head", "plane")
        self.info = buffer(dev, 0, np.frombuffer(
            struct.pack(f"<{len(order)}Q", *[self.bufs[k].device_address for k in order]), np.uint8))
