# SPDX-License-Identifier: GPL-3.0-or-later
"""The runtime brick index (docs/BRICK_LAYOUT.md) read from Warp kernels: the reference the renderer's and
the viewport's GPU code copy, checked against tests/data/unified/brick-layout like the numpy and Rust readers.

Arrays: ``top`` (u32, top grid, x fastest), ``child`` (u32, (rows, 8): every level's child rows stacked, level l
from ``child_base[l]``), ``edge_slot`` (u32), ``edge_bits`` (u32, (slots, 16)), ``edge_first`` (u32). The
functions are out of line (``inline=False``): inlined field functions made NVRTC take over 15 minutes.
"""

from __future__ import annotations

import numpy as np
import warp as wp

NONE = wp.constant(wp.uint32(0xFFFFFFFF))


@wp.func(inline=False)
def ix_find(top: wp.array(dtype=wp.uint32), child: wp.array2d(dtype=wp.uint32), child_base: wp.array(dtype=int),
            top0: wp.vec3i, dims: wp.vec3i, levels: int, level: int, c: wp.vec3i) -> wp.vec2i:
    """(row or -1, level the walk ended at) of brick ``c`` at ``level``; ``levels`` past the top grid."""
    t = levels - 1
    sh = t - level
    rx = (c[0] >> sh) - top0[0]
    ry = (c[1] >> sh) - top0[1]
    rz = (c[2] >> sh) - top0[2]
    if rx < 0 or ry < 0 or rz < 0 or rx >= dims[0] or ry >= dims[1] or rz >= dims[2]:
        return wp.vec2i(-1, levels)
    row = top[(rz * dims[1] + ry) * dims[0] + rx]
    if row == NONE:
        return wp.vec2i(-1, levels)
    at = t
    m = t
    while m > level:
        s = m - 1 - level
        k = ((c[0] >> s) & 1) | (((c[1] >> s) & 1) << 1) | (((c[2] >> s) & 1) << 2)
        nxt = child[child_base[m] + int(row), k]
        if nxt == NONE:
            return wp.vec2i(-1, at)
        row = nxt
        at = m - 1
        m = m - 1
    return wp.vec2i(int(row), at)


@wp.func
def _popc(x: wp.uint32) -> int:
    v = x - ((x >> wp.uint32(1)) & wp.uint32(0x55555555))
    v = (v & wp.uint32(0x33333333)) + ((v >> wp.uint32(2)) & wp.uint32(0x33333333))
    v = (v + (v >> wp.uint32(4))) & wp.uint32(0x0F0F0F0F)
    return int((v * wp.uint32(0x01010101)) >> wp.uint32(24))


@wp.func(inline=False)
def ix_edge_record(edge_slot: wp.array(dtype=wp.uint32), edge_bits: wp.array2d(dtype=wp.uint32),
                   edge_first: wp.array(dtype=wp.uint32), b: int, j: int) -> int:
    """Record row of local cell ``j`` of level-0 brick ``b``, or -1."""
    if b < 0 or b >= edge_slot.shape[0] or j < 0 or j > 511:
        return -1
    s = edge_slot[b]
    if s == NONE:
        return -1
    q = j >> 5
    bit = wp.uint32(j & 31)
    w = edge_bits[int(s), q]
    if ((w >> bit) & wp.uint32(1)) == wp.uint32(0):
        return -1
    below = int(0)
    for i in range(q):
        below += _popc(edge_bits[int(s), i])
    below += _popc(w & ((wp.uint32(1) << bit) - wp.uint32(1)))
    return int(edge_first[int(s)]) + below


@wp.kernel
def _find_kernel(top: wp.array(dtype=wp.uint32), child: wp.array2d(dtype=wp.uint32),
                 child_base: wp.array(dtype=int), top0: wp.vec3i, dims: wp.vec3i, levels: int, level: int,
                 q: wp.array(dtype=wp.vec3i), out: wp.array(dtype=wp.vec2i)):
    i = wp.tid()
    out[i] = ix_find(top, child, child_base, top0, dims, levels, level, q[i])


@wp.kernel
def _edge_kernel(edge_slot: wp.array(dtype=wp.uint32), edge_bits: wp.array2d(dtype=wp.uint32),
                 edge_first: wp.array(dtype=wp.uint32), cells: wp.array(dtype=wp.vec2i), out: wp.array(dtype=int)):
    i = wp.tid()
    out[i] = ix_edge_record(edge_slot, edge_bits, edge_first, cells[i][0], cells[i][1])


def upload(ix, device=None) -> dict:
    """Warp arrays of a ``layout.BrickIndex`` (levels' child tables stacked)."""
    kids = [np.zeros((0, 8), np.uint32)] + [np.asarray(c, np.uint32) for c in ix.child[1:]]
    base = np.zeros(len(kids), np.int32)
    base[1:] = np.cumsum([len(k) for k in kids])[:-1]
    child = np.concatenate(kids) if sum(len(k) for k in kids) else np.zeros((1, 8), np.uint32)
    bits = ix.edge_bits if len(ix.edge_bits) else np.zeros((1, 16), np.uint32)
    first = ix.edge_first if len(ix.edge_first) else np.zeros(1, np.uint32)
    return {"top": wp.array(ix.top, dtype=wp.uint32, device=device),
            "child": wp.array(child, dtype=wp.uint32, device=device),
            "child_base": wp.array(base, dtype=int, device=device),
            "top0": wp.vec3i(*[int(x) for x in ix.top0]), "dims": wp.vec3i(*[int(x) for x in ix.dims]),
            "levels": ix.levels,
            "edge_slot": wp.array(ix.edge_slot, dtype=wp.uint32, device=device),
            "edge_bits": wp.array(bits, dtype=wp.uint32, device=device),
            "edge_first": wp.array(first, dtype=wp.uint32, device=device)}


def find(g: dict, level: int, q: np.ndarray, device=None) -> tuple[np.ndarray, np.ndarray]:
    """Rows (-1 when absent) and stop levels of bricks ``q`` at ``level``, run as a Warp kernel."""
    q = np.ascontiguousarray(q, np.int32).reshape(-1, 3)
    out = wp.zeros(len(q), dtype=wp.vec2i, device=device)
    wp.launch(_find_kernel, len(q), [g["top"], g["child"], g["child_base"], g["top0"], g["dims"], g["levels"],
                                     int(level), wp.array(q, dtype=wp.vec3i, device=device), out], device=device)
    r = out.numpy()
    return r[:, 0], r[:, 1]


def edge_records(g: dict, cells: np.ndarray, device=None) -> np.ndarray:
    cells = np.ascontiguousarray(cells, np.int32).reshape(-1, 2)
    out = wp.zeros(len(cells), dtype=int, device=device)
    wp.launch(_edge_kernel, len(cells), [g["edge_slot"], g["edge_bits"], g["edge_first"],
                                         wp.array(cells, dtype=wp.vec2i, device=device), out], device=device)
    return out.numpy()
