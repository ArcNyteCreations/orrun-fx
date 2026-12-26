# SPDX-License-Identifier: GPL-3.0-or-later
"""Compiled LOD kernels (native/orrunfx-core/src/lodsel.rs): the 10B-sized select's timing and the viewport's edge
dedupe. Their saved answers: test_native_reference.py."""

from __future__ import annotations

import time

import numpy as np
import pytest
from orrunfx_testing import check_speed

from native_cases import select_table
from orrunfx.core import native


@pytest.mark.serial
def test_select_at_ten_billion_scale_is_fast():
    """10B points = 152,588 chunks of 65,536 (meshes: 610,352 of 16,384)."""
    for k in (152_588, 610_352):
        table = select_table(k, seed=1)
        side = 10.0 * k ** (1 / 3)
        native.lod_select(*table, (side / 2, side / 2, side / 2), 1000.0, 1.0, 200_000)
        t = time.perf_counter()
        for i in range(5):
            native.lod_select(*table, (side / 2 + i, side / 2, side / 3), 1000.0, 1.0, 200_000)
        per = (time.perf_counter() - t) / 5
        check_speed(per < 0.05, f"select on {k} chunks took {per * 1000:.1f} ms a camera (want a few ms)")


def test_unique_pairs_same_as_numpy():
    g = np.random.default_rng(4)
    for n, hi in ((0, 5), (1, 5), (100_000, 300), (300_000, 1 << 40)):
        a, b = g.integers(0, hi, n), g.integers(0, hi, n)
        want = np.unique(np.stack([np.minimum(a, b), np.maximum(a, b)], 1), axis=0)
        assert np.array_equal(native.unique_pairs(a, b), want)
