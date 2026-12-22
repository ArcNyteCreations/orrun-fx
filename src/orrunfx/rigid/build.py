# SPDX-License-Identifier: GPL-3.0-or-later
"""Scene tables both rigid solvers need: pieces that start inside each other, and what a breaking bond throws out."""

from __future__ import annotations

import numpy as np


def box_pairs(lo: np.ndarray, hi: np.ndarray, owner: list) -> list[tuple[int, int]]:
    """Pairs (i, j), i < j, sorted, of boxes from different owners whose interiors overlap: sweep and prune on x
    (each box meets only the boxes that start inside its x span), not every pair (B44: O(n^2) in pieces)."""
    _, group = np.unique(np.asarray(owner, dtype=object).astype(str), return_inverse=True)
    order = np.argsort(lo[:, 0], kind="stable")
    starts = lo[order, 0]
    out: list[tuple[int, int]] = []
    for a, i in enumerate(order):
        js = order[a + 1:np.searchsorted(starts, hi[i, 0], side="left")]
        if not len(js):
            continue
        hit = js[(group[js] != group[i]) & (lo[js] < hi[i]).all(axis=1) & (lo[i] < hi[js]).all(axis=1)]
        out += [(int(min(i, j)), int(max(i, j))) for j in hit]
    return sorted(out)


def overlapping_hulls(hulls: list, min_volume: float = 1.0e-9) -> list[tuple[int, int]]:
    """Of ``(solid, id, world hull points)``: pairs of ids from different solids whose hulls overlap from the start.

    A piece is collided by its convex hull, which also covers any hollow in it: a grip's socket round the
    guard fills in, and the guard's pieces start millimetres deep in the grip's. Contact then threw both apart
    at tens of metres a second before anything happened (a sword dropped from rest). Such parts are modeled
    touching, so they are joined or resting where they were built; pieces that only touch still collide."""
    if len(hulls) < 2:
        return []
    lo = np.array([h[2].min(axis=0) for h in hulls])
    hi = np.array([h[2].max(axis=0) for h in hulls])
    cand = box_pairs(lo, hi, [h[0] for h in hulls])
    if not cand:
        return []
    import manifold3d as m3

    solid = {}
    out = []
    for i, j in cand:
        for k in (i, j):
            if k not in solid:
                solid[k] = m3.Manifold.hull_points(hulls[k][2].astype(float))
        if (solid[i] ^ solid[j]).volume() > min_volume:
            out.append((hulls[i][1], hulls[j][1]))
    return out


def debris_of(br, bb, plain: bool = False) -> tuple[int, int, float]:
    """Debris chunks, dust points and chunk size [m] a crack of this breakable gives (``plain``: see debris_table)."""
    from ..destruction.materials import CHUNKS_PER_BREAK, DUST_PER_BREAK, dust_share

    piece = (bb.fracture.volume / max(len(bb.fracture.pieces), 1)) ** (1 / 3)
    return (0 if br.shards > 0 and not plain else int(round(CHUNKS_PER_BREAK * br.debris)),
            0 if br.dust_cloud > 0 and not plain else int(round(DUST_PER_BREAK * dust_share(bb.material.name) * br.dust)), 0.08 * piece)


def debris_table(scene, breakables: list, n_bonds: int, plain: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per bond: debris chunks, dust points and chunk size [m] thrown out where it breaks (none for joints).
    ``plain``: for a solver that has no shards or dust cloud, so everything gets these instead."""
    chunks, dust = np.zeros(n_bonds, np.int32), np.zeros(n_bonds, np.int32)
    size = np.zeros(n_bonds, np.float32)
    by_name = {br.name: br for br in scene.breakables}
    for bb in breakables:
        r = slice(bb.bonds.start, bb.bonds.stop)
        chunks[r], dust[r], size[r] = debris_of(by_name[bb.name], bb, plain)
    return chunks, dust, size


def shard_table(scene, breakables: list, area: np.ndarray, late=()) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per bond: shards its crack gives, (radius of a disc of the facet's area, smallest and largest shard, density) and
    the number of its breakable (rigid.shards.RigidShards). ``late``: (breakable, bonds) of pieces that broke again."""
    from .shards import sizes

    n, facet, kind = np.zeros(len(area)), np.zeros((len(area), 4), np.float32), np.zeros(len(area), np.int32)
    facet[:, 1:3] = 0.001
    by_name = {br.name: br for br in scene.breakables}
    for i, bb in enumerate(breakables):
        r = slice(bb.bonds.start, bb.bonds.stop)
        piece = (bb.fracture.volume / max(len(bb.fracture.pieces), 1)) ** (1 / 3)
        a = np.maximum(area[r], 0.0)
        # a crack of a third of a shard gets one every third time
        want = by_name[bb.name].shards * a
        n[r] = np.floor(want + np.random.default_rng(i + 17).random(len(a)))
        facet[r, 0], facet[r, 3], kind[r] = np.sqrt(a / np.pi), bb.material.density, i
        facet[r, 1:3] = sizes(piece)
    for i, (bb, r) in enumerate(late):
        piece = 0.6 * (bb.fracture.volume / max(len(bb.fracture.pieces), 1)) ** (1 / 3)
        want = by_name[bb.name].shards * np.maximum(area[r], 0.0)
        # (a number of its own for each bond, whichever came before it)
        n[r] = np.floor(want + (r * 0.6180339887498949) % 1.0)
        facet[r, 0], facet[r, 3], kind[r] = np.sqrt(np.maximum(area[r], 0.0) / np.pi), bb.material.density, i
        facet[r, 1:3] = sizes(piece)
    return n, facet, kind
