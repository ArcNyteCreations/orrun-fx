# SPDX-License-Identifier: GPL-3.0-or-later
"""The kernels behind Import Body's skin against a second method (docs/NATIVE_CORE.md)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from orrunfx.core import native


def test_facing_near_finds_what_a_tree_finds():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, [1, 1, 0.1], (3000, 3))
    t = rng.normal(size=(3000, 3))
    t *= 0.1 / np.linalg.norm(t, axis=1, keepdims=True)
    a, b = native.core("facing_near").facing_near(x, t, 5, 0.15)
    d, j = cKDTree(np.c_[x, t]).query(np.c_[x, -t], k=5, distance_upper_bound=0.15)
    i, k = np.nonzero(np.isfinite(d))
    assert len(i) > 5000 and np.array_equal(a, i) and np.array_equal(b, j[i, k])


def test_wish_equations_are_the_normal_equations():
    rng = np.random.default_rng(2)
    n, m = 200, 25
    at, w, way, want, each = rng.integers(-1, m, (n, 6)), rng.normal(size=(n, 6)), rng.normal(size=(n, 3)), rng.normal(size=n), rng.uniform(0.1, 1, n)
    C = np.zeros((n, 3 * m))
    for r in range(n):
        for c in range(6):
            if at[r, c] >= 0:
                C[r, 3 * at[r, c]:3 * at[r, c] + 3] += w[r, c] * way[r]
    ptr, col, blocks, b = native.core("wish_equations").wish_equations(at, w, way, want, each, m)
    A = sp.bsr_matrix((blocks.reshape(-1, 3, 3), col, ptr), (3 * m, 3 * m)).toarray()
    np.testing.assert_allclose(A, C.T @ (each[:, None] * C), atol=1e-9)
    np.testing.assert_allclose(b, C.T @ (each * want), atol=1e-9)


def test_skin_follow_reaches_the_colour_the_model_can_make():
    """Colours made by the model from known melanin and blood come back as those, read by scipy between the grid's points."""
    from orrunfx.character import scan_skin as SS
    from orrunfx.character import skin_detail as SD
    from orrunfx.character import skin_optics as SO

    old, SS._GRID = SS._GRID, SS.skin_grid(22, 30)
    SD._table.cache_clear()
    try:
        axes, lab = SD._table()

        def model(P):
            at = np.stack([np.interp(np.log(P[:, k]) if k in (0, 2, 4) else P[:, k], np.log(a) if k in (0, 2, 4) else a,
                                     np.arange(len(a))) for k, a in enumerate(axes)])  # fmt: skip
            return np.stack([map_coordinates(lab[..., j], at, order=1, mode="nearest") for j in range(3)], 1)

        rng = np.random.default_rng(3)
        s = SO.Skin()
        P = np.tile([0.06, 0.5, 0.03, 0.8, s.epidermis_mm, 1.2], (4 * 64, 1))
        want = P.copy()
        want[:, 0] *= np.exp(rng.uniform(-0.25, 0.25, len(P)))
        rgb = np.clip(SO.lab_to_srgb(model(want)), 0, 1) * 255
        got = SD.follow_colour(P, rgb, 8, rounds=2)
        assert np.linalg.norm(model(P) - model(want), axis=1).mean() > 1.0
        assert np.linalg.norm(model(got) - model(want), axis=1).max() < 0.3
        assert np.array_equal(got[:, [1, 3, 4, 5]], P[:, [1, 3, 4, 5]])
    finally:
        SS._GRID = old
        SD._table.cache_clear()
