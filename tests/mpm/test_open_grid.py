# SPDX-License-Identifier: GPL-3.0-or-later
"""Sand, snow and mud without a box (docs/plans/sims-cache-boxless.md gates B1b-B1d): the grid is a hash of the
blocks the material touches, wherever it is. B1a (a sand column well inside the old box moves bit for bit as on
the boxed grid) is checked against main once and reported in the PR."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("slangpy")

from orrunfx.mpm import materials as M  # noqa: E402

DX = 0.02


def _device():
    from orrunfx.simkit import device

    try:
        return device.make_device()
    except Exception as e:  # no Vulkan driver at all
        pytest.skip(f"no Vulkan device: {e}")


def _pile(at, n=6):
    g = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
    return ((g + 0.5) * DX / 2 + np.asarray(at, float)).astype(np.float32)


def _core(dev, x, **kw):
    from orrunfx.mpm.core import MpmCore

    m = M.resolve("sand")
    return MpmCore(np.full(3, -3 * DX), DX, M.record(m, (DX / 2) ** 3)[None], x, np.zeros_like(x),
                   np.zeros(len(x), np.uint32), np.tile(np.asarray(M.plastic_start(m), np.float32), (len(x), 1)),
                   [M.wave_speed(m)], **{"ground": 0.0, "dev": dev, **kw})


def _run(core, frames=6):
    for _ in range(frames):
        core.run(1 / 60)
    return core.read("x"), core.active_blocks()


def test_b1b_two_piles_a_kilometre_apart_cost_what_each_costs_alone():
    """B1b: a pile at the origin and one 1 km away (a box round both would be 10^9 blocks): the grid holds the blocks
    the two hold alone, and each pile moves bit for bit as it does alone."""
    dev = _device()
    a, b = _pile((0.0, 0.0, 0.01)), _pile((1000.0, 0.0, 0.01))
    alone = []
    for x in (a, b):
        core = _core(dev, x)
        alone.append(_run(core))
        core.close()
    core = _core(dev, np.concatenate([a, b]))
    both, blocks = _run(core)
    core.close()
    assert blocks == alone[0][1] + alone[1][1]
    assert np.array_equal(both[: len(a)], alone[0][0]) and np.array_equal(both[len(a):], alone[1][0])


def test_b1c_material_past_the_kill_height_leaves_the_grid():
    """B1c: no ground; a clump falls freely and one particle starts just above the kill height a metre away: it
    leaves the grid (stays where it crossed, still) and the clump moves bit for bit as without it."""
    dev = _device()
    clump = _pile((0.0, 0.0, 1.0), n=4)
    stray = np.array([[1.0, 0.0, -0.49]], np.float32)  # 4 frames fall 2.2 cm
    runs = []
    for x in (clump, np.concatenate([clump, stray])):
        core = _core(dev, x, ground=None, kill_z=-0.5)
        runs.append(_run(core, 4))
        gone = core.gone()
        core.close()
    assert gone.tolist() == [False] * len(clump) + [True]
    assert runs[1][0][-1, 2] >= -0.5 - 1e-6  # it stopped where it crossed
    assert np.array_equal(runs[1][0][: len(clump)], runs[0][0])
    assert runs[1][1] == runs[0][1]  # the grid holds nothing for it


def test_b1d_the_block_budget_stops_with_an_error_that_names_it():
    """B1d: a spray that needs more blocks than max_blocks: the frame stops with an error naming the budget, and
    the particles are as they were before that frame (nothing lost)."""
    dev = _device()
    rng = np.random.default_rng(3)
    x = (rng.uniform(-1, 1, (400, 3)) + [0, 0, 1.5]).astype(np.float32)  # 400 particles, each in blocks of its own
    core = _core(dev, x, max_blocks=64)
    before = core.read("x")
    with pytest.raises(RuntimeError, match="max_blocks = 64"):
        core.run(1 / 60)
    assert np.array_equal(core.read("x"), before)
    core.close()


def test_a_grown_pool_starts_with_an_empty_hash_and_changes_nothing(monkeypatch):
    """A call that overflows the pool is redone on a bigger one: the result equals a run that never grew, even when
    the new buffers' memory holds stale bytes (zeros here, which are not EMPTY keys)."""
    import orrunfx.mpm.core as core_mod

    dev = _device()
    x = _pile((0.0, 0.0, 0.0))
    ref = _core(dev, x.copy())
    _run(ref)
    small = _core(dev, x.copy())
    plain = core_mod.buffer
    monkeypatch.setattr(core_mod, "buffer", lambda d, n, data=None: plain(d, n, np.zeros(n, np.uint8) if data is None
                                                                          else data))
    small._alloc_pool(4)
    small._clear_table()
    _run(small)
    assert small.grows > 0
    assert np.array_equal(ref.read("x"), small.read("x"))
