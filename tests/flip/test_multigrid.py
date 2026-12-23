# SPDX-License-Identifier: GPL-3.0-or-later
"""The pressure solve on coarser grids (flip/core.py ``multigrid``): gate M1 of docs/plans/large-water.md."""

import numpy as np
import pytest


def _tank(multigrid, wide, deep, dx=0.125, **kw):
    """A tank of water with a wave on it and a box in it, walls round it."""
    from orrunfx.flip.core import FlipCore

    side = np.arange(dx / 4, wide, dx / 2)
    x = np.stack(np.meshgrid(side, side, np.arange(dx / 4, deep + 0.2, dx / 2), indexing="ij"), -1).reshape(-1, 3)
    x = x[x[:, 2] < deep + 0.2 * np.sin(2 * np.pi * x[:, 0] / wide)].astype(np.float32)
    c = FlipCore(dx, x, np.zeros_like(x), ground=0.0, origin=(0, 0, 0), multigrid=multigrid, **kw)
    boxes = np.zeros((5, 24), np.float32)
    boxes[:, :3], boxes[:, 6], boxes[:, 7:10] = wide / 2, 1.0, (wide / 2 + 1, wide / 2 + 1, deep + 2)
    for k, (a, at) in enumerate(((0, -0.5), (0, wide + 0.5), (1, -0.5), (1, wide + 0.5))):
        boxes[k, a], boxes[k, 7 + a] = at, 0.5
    boxes[4, 2], boxes[4, 7:10], boxes[4, 19] = deep - 0.1, wide / 8, 1.0
    c.set_boxes(boxes)
    return c


def _pressure(c):
    cells, p = c.read_pressure()
    return p[np.lexsort(cells.T)]


def test_it_gives_the_same_water(vulkan):
    """The same velocities, pressures and push on the box as the plain solve, both solved tightly."""
    out = []
    for mg in (False, True):
        c = _tank(mg, 2.0, 1.5, tol=1e-6)
        c.run(0.01)
        assert c.unconverged == 0
        out.append((c.read("v"), _pressure(c), c.box_impulses()[4]))
    (v, p, f), (w, q, g) = out
    assert np.abs(v).max() > 0.05
    assert np.abs(v - w).max() < 1e-4
    assert np.abs(p - q).max() < 1e-3 * p.max()
    assert g == pytest.approx(f, abs=1e-3 * np.abs(f).max())


def test_deep_water_takes_few_rounds(vulkan):
    """M1: under a fifth of the plain solve's rounds in deep water, and hardly more there than in shallow water."""
    rounds = {}
    for mg, deep in ((False, 5.0), (False, 1.25), (True, 5.0), (True, 1.25)):
        c = _tank(mg, 2.0, deep)
        c.run(0.005)
        assert c.unconverged == 0
        rounds[mg, deep] = c.last_iters / c.last_substeps
    assert rounds[True, 5.0] < 0.2 * rounds[False, 5.0]
    assert rounds[True, 5.0] - rounds[True, 1.25] < 0.25 * (rounds[False, 5.0] - rounds[False, 1.25])


def test_it_repeats_to_the_bit(vulkan):
    runs = []
    for _ in range(2):
        c = _tank(True, 2.0, 1.0)
        for _ in range(3):
            c.run(0.02)
        runs.append((c.read("x"), c.read("v")))
    assert np.array_equal(runs[0][0], runs[1][0]) and np.array_equal(runs[0][1], runs[1][1])


def test_two_waters_far_apart(vulkan):
    """The coarser grids hold only the places with water: two pools 10 km apart solve as one does."""
    from orrunfx.flip.core import FlipCore

    side = np.arange(0.025, 1.0, 0.05)
    x = np.stack(np.meshgrid(side, side, side, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    far = x + np.array([-8192.0, 6144.0, 0.0], np.float32)
    v = []
    for pts in (x, np.concatenate([x, far])):
        c = FlipCore(0.1, pts, np.zeros_like(pts), ground=0.0, origin=(0, 0, 0), multigrid=True, tol=1e-6)
        c.run(0.005)
        assert c.unconverged == 0
        v.append(c.read("v")[: len(x)])
    assert np.abs(v[0] - v[1]).max() < 1e-4
