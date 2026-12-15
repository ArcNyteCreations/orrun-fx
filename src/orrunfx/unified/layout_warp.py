# SPDX-License-Identifier: GPL-3.0-or-later
"""The runtime brick index (docs/BRICK_LAYOUT.md) read from Warp kernels: the reference the renderer's and
the viewport's GPU code copy, checked against tests/data/unified/brick-layout like the numpy and Rust readers.

Arrays (u32 uploaded as int32, so NONE reads as -1): ``top`` (top grid, x fastest), ``child`` ((rows, 8): every
level's child rows stacked, level l from ``child_base[l]``), ``edge_slot``, ``edge_bits`` ((slots, 16)),
``edge_first``. The
functions are out of line (``inline=False``): inlined field functions made NVRTC take over 15 minutes.
"""

from __future__ import annotations

import numpy as np
import warp as wp

# u32 arrays are uploaded as int32 views: NONE (0xFFFFFFFF) reads as -1, masks keep their bits


@wp.func(inline=False)
def ix_find(top: wp.array(dtype=wp.int32), child: wp.array2d(dtype=wp.int32), child_base: wp.array(dtype=int),
            t0x: int, t0y: int, t0z: int, dx: int, dy: int, dz: int, levels: int, level: int,
            cx: int, cy: int, cz: int) -> wp.vec2i:
    """(row or -1, level the walk ended at) of brick (cx, cy, cz) at ``level``; ``levels`` past the top grid."""
    t = levels - 1
    sh = t - level
    rx = (cx >> sh) - t0x
    ry = (cy >> sh) - t0y
    rz = (cz >> sh) - t0z
    if rx < 0 or ry < 0 or rz < 0 or rx >= dx or ry >= dy or rz >= dz:
        return wp.vec2i(-1, levels)
    row = int(top[(rz * dy + ry) * dx + rx])
    if row < 0:
        return wp.vec2i(-1, levels)
    at = t
    m = t
    while m > level:
        s = m - 1 - level
        k = ((cx >> s) & 1) | (((cy >> s) & 1) << 1) | (((cz >> s) & 1) << 2)
        nxt = int(child[child_base[m] + row, k])
        if nxt < 0:
            return wp.vec2i(-1, at)
        row = nxt
        at = m - 1
        m = m - 1
    return wp.vec2i(row, at)


@wp.func
def _popc16(v: int) -> int:
    v = v - ((v >> 1) & 0x5555)
    v = (v & 0x3333) + ((v >> 2) & 0x3333)
    v = (v + (v >> 4)) & 0x0F0F
    return (v + (v >> 8)) & 0x1F


@wp.func
def _popc(w: int) -> int:
    return _popc16(w & 0xFFFF) + _popc16((w >> 16) & 0xFFFF)


@wp.func(inline=False)
def ix_edge_record(edge_slot: wp.array(dtype=wp.int32), edge_bits: wp.array2d(dtype=wp.int32),
                   edge_first: wp.array(dtype=wp.int32), b: int, j: int) -> int:
    """Record row of local cell ``j`` of level-0 brick ``b``, or -1."""
    if b < 0 or b >= edge_slot.shape[0] or j < 0 or j > 511:
        return -1
    s = int(edge_slot[b])
    if s < 0:
        return -1
    q = j >> 5
    bit = j & 31
    w = int(edge_bits[s, q])
    if ((w >> bit) & 1) == 0:
        return -1
    below = int(0)
    for i in range(q):
        below += _popc(int(edge_bits[s, i]))
    low = w & 0x7FFFFFFF
    if bit < 31:
        low = w & ((1 << bit) - 1)
    below += _popc(low)
    return int(edge_first[s]) + below


@wp.kernel
def _find_kernel(top: wp.array(dtype=wp.int32), child: wp.array2d(dtype=wp.int32),
                 child_base: wp.array(dtype=int), top0: wp.array(dtype=int), dims: wp.array(dtype=int), levels: int,
                 level: int, q: wp.array2d(dtype=int), out: wp.array2d(dtype=int)):
    i = wp.tid()
    r = ix_find(top, child, child_base, top0[0], top0[1], top0[2], dims[0], dims[1], dims[2], levels, level,
                q[i, 0], q[i, 1], q[i, 2])
    out[i, 0] = r[0]  # ty: ignore[not-subscriptable]  (Warp vectors index in kernels)
    out[i, 1] = r[1]  # ty: ignore[not-subscriptable]


@wp.kernel
def _edge_kernel(edge_slot: wp.array(dtype=wp.int32), edge_bits: wp.array2d(dtype=wp.int32),
                 edge_first: wp.array(dtype=wp.int32), cells: wp.array2d(dtype=int), out: wp.array(dtype=int)):
    i = wp.tid()
    out[i] = ix_edge_record(edge_slot, edge_bits, edge_first, cells[i, 0], cells[i, 1])


def upload(ix, device=None) -> dict:
    """Warp arrays of a ``layout.BrickIndex`` (levels' child tables stacked)."""
    kids = [np.zeros((0, 8), np.uint32)] + [np.asarray(c, np.uint32) for c in ix.child[1:]]
    base = np.zeros(len(kids), np.int32)
    base[1:] = np.cumsum([len(k) for k in kids])[:-1]
    child = np.concatenate(kids) if sum(len(k) for k in kids) else np.zeros((1, 8), np.uint32)
    bits = ix.edge_bits if len(ix.edge_bits) else np.zeros((1, 16), np.uint32)
    first = ix.edge_first if len(ix.edge_first) else np.zeros(1, np.uint32)
    def i32(a):
        return wp.array(np.ascontiguousarray(a, np.uint32).view(np.int32), dtype=wp.int32, device=device)

    return {"top": i32(ix.top), "child": i32(child), "child_base": wp.array(base, dtype=int, device=device),
            "top0": wp.array(np.asarray(ix.top0, np.int32), dtype=int, device=device),
            "dims": wp.array(np.asarray(ix.dims, np.int32), dtype=int, device=device),
            "levels": ix.levels, "edge_slot": i32(ix.edge_slot), "edge_bits": i32(bits), "edge_first": i32(first)}


def find(g: dict, level: int, q: np.ndarray, device=None) -> tuple[np.ndarray, np.ndarray]:
    """Rows (-1 when absent) and stop levels of bricks ``q`` at ``level``, run as a Warp kernel."""
    q = np.ascontiguousarray(q, np.int32).reshape(-1, 3)
    out = wp.zeros((len(q), 2), dtype=int, device=device)
    wp.launch(_find_kernel, len(q), [g["top"], g["child"], g["child_base"], g["top0"], g["dims"], g["levels"],
                                     int(level), wp.array(q, dtype=int, device=device), out], device=device)
    r = out.numpy()
    return r[:, 0], r[:, 1]


def edge_records(g: dict, cells: np.ndarray, device=None) -> np.ndarray:
    cells = np.ascontiguousarray(cells, np.int32).reshape(-1, 2)
    out = wp.zeros(len(cells), dtype=int, device=device)
    wp.launch(_edge_kernel, len(cells), [g["edge_slot"], g["edge_bits"], g["edge_first"],
                                         wp.array(cells, dtype=int, device=device), out], device=device)
    return out.numpy()
