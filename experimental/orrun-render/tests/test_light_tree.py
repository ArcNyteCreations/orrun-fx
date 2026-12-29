# SPDX-License-Identifier: GPL-3.0-or-later
"""The light tree is built a level at a time; here it is against the same rule worked one node at a time."""

import numpy as np
import pytest
from orrunrender.lights import build_light_tree
from orrunrender.slang.film import _tree_depth


def one_at_a_time(cen, lo, hi, power):
    """[(box low, box high, power, parent, light or -1)] in the order a walk down meets them."""
    nodes = [None]
    stack, depth = [(np.arange(len(power)), 0, -1, 0)], 0
    while stack:
        idx, k, parent, d = stack.pop()
        depth = max(depth, d)
        nodes[k] = (lo[idx].min(0), hi[idx].max(0), power[idx].sum(), parent, int(idx[0]) if len(idx) == 1 else -1)
        if len(idx) == 1:
            continue
        axis = int(np.argmax(np.ptp(cen[idx], axis=0)))
        order = idx[np.argsort(cen[idx][:, axis], kind="stable")]
        cum = np.cumsum(power[order])
        half = int(np.searchsorted(cum, cum[-1] * 0.5)) + 1 if cum[-1] > 0 else len(order) // 2
        half = min(max(half, 1), len(order) - 1)
        a = len(nodes)
        nodes += [None, None]
        stack += [(order[:half], a, k, d + 1), (order[half:], a + 1, k, d + 1)]
    return nodes, depth


@pytest.mark.parametrize("n", [1, 2, 7, 300])
@pytest.mark.parametrize("power", ["any", "equal", "none"])
def test_the_light_tree_follows_its_rule(n, power):
    rng = np.random.default_rng(n)
    cen = rng.integers(0, 5, (n, 3)).astype(float)  # (ties on purpose)
    p = {"any": rng.random(n), "equal": np.full(n, 0.1), "none": np.zeros(n)}[power]
    got = build_light_tree(cen, cen - 0.5, cen + 0.5, p, n + 2, np.arange(n))
    nodes, depth = one_at_a_time(cen, cen - 0.5, cen + 0.5, p)
    assert len(got["power"]) == len(nodes) and _tree_depth(got["parent"]) == depth
    for k, (lo, hi, total, parent, light) in enumerate(nodes):
        assert np.array_equal(got["lo"][k], lo.astype(np.float32)) and np.array_equal(got["hi"][k], hi.astype(np.float32))
        assert got["power"][k] == np.float32(total) and got["parent"][k] == parent
        if light >= 0:
            assert got["child_a"][k] == -1 - light and got["leaf_of"][light] == k
