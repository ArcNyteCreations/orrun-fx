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
    nodes_lo, nodes_hi, nodes_p, ca, cb, par = [], [], [], [], [], []
    leaf_of = np.zeros(max(n, 1), dtype=np.int32)

    def new_node(parent: int) -> int:
        nodes_lo.append(np.zeros(3))
        nodes_hi.append(np.zeros(3))
        nodes_p.append(0.0)
        ca.append(0)
        cb.append(0)
        par.append(parent)
        return len(ca) - 1

    stack = [(np.arange(n), new_node(-1))]
    while stack:
        idx, k = stack.pop()
        nodes_lo[k] = lo[idx].min(0)
        nodes_hi[k] = hi[idx].max(0)
        nodes_p[k] = float(power[idx].sum())
        if len(idx) == 1:
            ca[k], cb[k] = -1 - int(idx[0]), -1
            leaf_of[idx[0]] = k
            continue
        cen = centroids[idx]
        axis = int(np.argmax(cen.max(0) - cen.min(0)))
        order = idx[np.argsort(cen[:, axis], kind="stable")]
        cum = np.cumsum(power[order])
        half = int(np.searchsorted(cum, cum[-1] * 0.5)) + 1 if cum[-1] > 0 else len(order) // 2
        half = min(max(half, 1), len(order) - 1)
        a, b = new_node(k), new_node(k)
        ca[k], cb[k] = a, b
        stack.append((order[:half], a))
        stack.append((order[half:], b))
    lot = np.full(max(n_tris, 1), -1, dtype=np.int32)
    lot[light_tris[:n]] = np.arange(n, dtype=np.int32)
    return {"lo": np.array(nodes_lo, np.float32), "hi": np.array(nodes_hi, np.float32),
            "power": np.array(nodes_p, np.float32), "child_a": np.array(ca, np.int32), "child_b": np.array(cb, np.int32),
            "parent": np.array(par, np.int32), "leaf_of": leaf_of, "light_of_tri": lot}
