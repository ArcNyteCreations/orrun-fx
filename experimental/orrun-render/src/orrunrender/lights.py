# SPDX-License-Identifier: GPL-3.0-or-later
"""Host side of light sampling: the light tree NEE walks past LOCAL_LIGHTS_MAX emitting triangles
(slang/lights.slang reads it), and the Sobol direction numbers of the sampler (slang/sampler.slang)."""

from __future__ import annotations

import numpy as np

LOCAL_LIGHTS_MAX = 64  # up to this many emitting triangles NEE weighs each one; past it, the tree


# Directions for dimensions 1-3 from Joe and Kuo's table (new-joe-kuo-6.21201).
def _sobol_directions() -> np.ndarray:
    dirs = np.zeros((4, 32), dtype=np.uint64)
    dirs[0] = [1 << (31 - i) for i in range(32)]
    for d, (sdeg, a, m0) in enumerate(((1, 0, [1]), (2, 1, [1, 3]), (3, 1, [1, 3, 1])), start=1):
        m = list(m0)
        for k in range(sdeg, 32):
            v = m[k - sdeg] ^ (m[k - sdeg] << sdeg)
            for j in range(1, sdeg):
                if (a >> (sdeg - 1 - j)) & 1:
                    v ^= m[k - j] << j
            m.append(v)
        dirs[d] = [(m[k] << (31 - k)) & 0xFFFFFFFF for k in range(32)]
    return dirs.astype(np.uint32).ravel()


SOBOL_DIRECTIONS = _sobol_directions()


def build_light_tree(centroids: np.ndarray, lo: np.ndarray, hi: np.ndarray, power: np.ndarray, n_tris: int,
                     light_tris: np.ndarray) -> dict[str, np.ndarray]:
    """Binary tree over lights (rows of the arrays), split at the power-weighted median of the longest
    axis of the centroids' box: node boxes, powers, children (a leaf's child_a is -1 - light), parents, each light's
    leaf and each triangle's light (-1 = none)."""
    n = len(power)
    nodes = max(2 * n - 1, 1)
    # Level by level, with all the nodes of one size split in one numpy call: a scene with many glowing triangles (screens)
    # spent a minute here node by node. Each row is worked as that node alone would be, so the tree is the same to the bit.
    nlo, nhi, npow = np.zeros((nodes, 3)), np.zeros((nodes, 3)), np.zeros(nodes)
    ca, cb = np.zeros(nodes, np.int64), np.zeros(nodes, np.int64)
    order = np.arange(n)  # the lights, each node's a run of them
    ids, starts, sizes = np.zeros(min(n, 1), np.int64), np.zeros(min(n, 1), np.int64), np.full(min(n, 1), n, np.int64)
    made = 1
    while len(ids):
        below: list[tuple] = []
        for size in np.unique(sizes):
            at = sizes == size
            k, s0 = ids[at], starts[at]
            where = s0[:, None] + np.arange(size)
            idx = order[where]
            nlo[k], nhi[k], npow[k] = lo[idx].min(1), hi[idx].max(1), power[idx].sum(1)
            if size == 1:
                ca[k], cb[k] = -1 - idx[:, 0], -1
                continue
            cen = centroids[idx]
            axis = np.argmax(cen.max(1) - cen.min(1), axis=1)
            by = np.argsort(np.take_along_axis(cen, axis[:, None, None], 2)[:, :, 0], axis=1, kind="stable")
            idx = np.take_along_axis(idx, by, 1)
            order[where] = idx
            cum = np.cumsum(power[idx], axis=1)
            total = cum[:, -1]
            half = np.where(total > 0, (cum < total[:, None] * 0.5).sum(1) + 1, size // 2)
            half = np.clip(half, 1, size - 1)
            a_id = made + 2 * np.arange(len(k))
            made += 2 * len(k)
            ca[k], cb[k] = a_id, a_id + 1
            below.append((a_id, s0, half))
            below.append((a_id + 1, s0 + half, size - half))
        ids, starts, sizes = (np.concatenate([x[j] for x in below]) if below else np.zeros(0, np.int64) for j in range(3))
    # numbered as a walk down the tree meets them (second child's side first), the children of a node side by side
    left, right = ca.tolist(), cb.tolist()
    number, parent = [0] * nodes, [-1] * nodes
    stack, count = [0] if n else [], 1
    while stack:
        k = stack.pop()
        if left[k] >= 0:
            for c in (left[k], right[k]):
                number[c], parent[count] = count, number[k]
                count += 1
                stack.append(c)
    number = np.asarray(number, np.int64)
    back = np.argsort(number)  # the node that has each number
    nodes_lo, nodes_hi, nodes_p = nlo[back], nhi[back], npow[back]
    inner = ca[back] >= 0
    child_a, child_b = ca[back], cb[back]
    child_a[inner], child_b[inner] = number[child_a[inner]], number[child_b[inner]]
    leaf_of = np.zeros(max(n, 1), dtype=np.int32)
    leaves = np.flatnonzero(~inner) if n else np.zeros(0, np.int64)
    leaf_of[-1 - child_a[leaves]] = leaves
    lot = np.full(max(n_tris, 1), -1, dtype=np.int32)
    lot[light_tris[:n]] = np.arange(n, dtype=np.int32)
    return {"lo": np.array(nodes_lo, np.float32), "hi": np.array(nodes_hi, np.float32),
            "power": np.array(nodes_p, np.float32), "child_a": np.array(child_a, np.int32), "child_b": np.array(child_b, np.int32),
            "parent": np.array(parent, np.int32), "leaf_of": leaf_of, "light_of_tri": lot}
