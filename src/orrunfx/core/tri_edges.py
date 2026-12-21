# SPDX-License-Identifier: GPL-3.0-or-later
"""The edges of a triangle mesh and the pairs of faces that meet at them, in the order a walk over the faces finds
them (solid cloth hinges, crumpled sheets, crumple sound). Plain numpy; no loop over faces."""

from __future__ import annotations

import numpy as np


def _grouped(tris: np.ndarray):
    """Every face side as (a, b, opposite corner), face by face; the order that puts an edge's sides together (each
    edge's in face order); and where each edge starts in it, with its number of sides."""
    f = np.asarray(tris, np.int64).reshape(-1, 3)
    side = np.stack([f, f[:, [1, 2, 0]], f[:, [2, 0, 1]]], 2).reshape(-1, 3)
    if not len(f):
        none = np.zeros(0, np.int64)
        return side, none, none, none
    lo, hi = np.minimum(side[:, 0], side[:, 1]), np.maximum(side[:, 0], side[:, 1])
    base = lo.min()
    key = (lo - base) * (hi.max() - base + 1) + (hi - base)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    start = np.nonzero(np.r_[True, ks[1:] != ks[:-1]])[0]
    return side, order, start, np.diff(np.r_[start, len(ks)])


def paired_sides(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The two sides (a, b, opposite corner) of every edge between two faces, wound as each face has them, in the
    order the second face names the edge. An edge with four faces gives two pairs; an odd side out gives none."""
    side, order, start, count = _grouped(tris)
    rank = np.arange(len(order)) - np.repeat(start, count)
    head = np.nonzero((rank % 2 == 0) & (rank + 1 < np.repeat(count, count)))[0]
    one, two = order[head], order[head + 1]
    by = np.argsort(two)
    return side[one[by]], side[two[by]]


def edges_and_quads(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique edges (E, 2) as (low, high), in the order the faces first name them, and for every edge with exactly
    two faces (a, b, c, d): its ends as the first face has them and the opposite corners of the two."""
    side, order, start, count = _grouped(tris)
    seen = np.argsort(order[start])
    start, count = start[seen], count[seen]
    edges = np.sort(side[order[start], :2], 1)
    inner = start[count == 2]
    if not len(inner):
        return edges, np.zeros((0, 4), np.int64)
    return edges, np.concatenate([side[order[inner]], side[order[inner + 1], 2:]], 1)
