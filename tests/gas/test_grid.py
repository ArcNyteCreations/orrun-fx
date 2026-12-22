# SPDX-License-Identifier: GPL-3.0-or-later
"""Sparse tile grid: tiles wake and sleep without losing or leaking values."""

import numpy as np
import pytest
import warp as wp

from orrunfx.gas.grid import TileGrid
from orrunfx.gas.tiles import hash_lookup

wp.config.quiet = True


def grid(**kw):
    return TileGrid((0, 0, 0), (1.0, 0.5, 0.75), 1 / 32, device="cpu", capacity=2, **kw)


def test_shape_and_tiles():
    g = grid()
    assert g.shape == (32, 16, 24)
    assert g.tiles_shape == (4, 2, 3)
    assert g.n_active == 0
    t = g.tiles_in_box((0.3, 0.1, 0.1), (0.35, 0.12, 0.2))
    assert {tuple(x) for x in t} == {(1, 0, 0)}
    # open sides have no end: a box far outside the nominal domain still has tiles, to negative coordinates too
    assert len(g.tiles_in_box((5, 5, 5), (6, 6, 6))) == 125
    assert {tuple(x) for x in g.tiles_in_box((-0.3, 0.1, 0.1), (-0.26, 0.12, 0.2))} == {(-2, 0, 0)}
    # behind closed sides nothing is: those are walls
    assert len(grid(closed=63).tiles_in_box((5, 5, 5), (6, 6, 6))) == 0


def test_values_survive_and_new_tiles_start_empty():
    g = grid()
    g.add_field("a")
    m = np.zeros(g.tiles_shape, bool)
    m[0, 0, 0] = m[3, 1, 2] = True
    g.set_tiles(m)
    data = np.random.default_rng(1).random(g.shape).astype(np.float32)
    g.set_dense("a", data)
    m2 = m.copy()
    m2[1:3, :, :] = True  # grows past the capacity of 2
    info = g.set_tiles(m2)
    assert info["added"] == 12 and info["removed"] == 0 and g.capacity >= 14
    d = g.dense("a")
    np.testing.assert_array_equal(d[0:8, 0:8, 0:8], data[0:8, 0:8, 0:8])
    np.testing.assert_array_equal(d[24:32, 8:16, 16:24], data[24:32, 8:16, 16:24])
    assert not d[8:24].any()  # new tiles are zero


def test_freed_slots_are_zeroed_before_reuse():
    g = grid()
    g.add_field("a")
    m = np.zeros(g.tiles_shape, bool)
    m[0, 0, 0] = True
    g.set_tiles(m)
    g.set_dense("a", np.ones(g.shape, np.float32))
    m[0, 0, 0] = False
    m[2, 1, 1] = True
    g.set_tiles(m)  # takes the freed slot
    assert g.dense("a").sum() == 0.0


def test_slot_order_is_domain_order():
    g = grid()
    m = np.zeros(g.tiles_shape, bool)
    m[3, 1, 2] = m[0, 1, 0] = m[2, 0, 1] = True
    g.set_tiles(m)
    assert [tuple(t) for t in g.active_tiles()] == [(0, 1, 0), (2, 0, 1), (3, 1, 2)]


def test_rejects_bad_boxes():
    with pytest.raises(ValueError):
        TileGrid((0, 0, 0), (1, 1, 0), 0.1)
    with pytest.raises(ValueError):
        TileGrid((0, 0, 0), (1, 1, 1), 0.0)


def test_tile_index_is_sparse_for_a_town_sized_domain():
    """A 1 km x 1 km x 200 m domain at 10 cm (3.9 GB as one int per tile): a campfire's index is kilobytes."""
    g = TileGrid((0, 0, 0), (1000.0, 1000.0, 200.0), 0.1, device="cpu")
    g.add_field("a")
    fire = g.tiles_in_box((500.0, 500.0, 0.0), (502.0, 502.0, 4.0))
    g.set_tiles(fire)
    assert g.n_active == len(fire) and g.index_bytes() < 1e6
    assert g.slot_at(*fire[0]) >= 0 and g.slot_at(0, 0, 0) == -1


def test_far_apart_tiles_all_look_up_right():
    """Smoke at far corners of one domain: the device hash holds just those tiles."""
    g = TileGrid((0, 0, 0), (200.0, 200.0, 40.0), 0.1, device="cpu")
    g.add_field("a")
    far = np.array([[0, 0, 0], [249, 249, 49], [120, 3, 20]])
    g.set_tiles(far)
    assert [tuple(t) for t in g.active_tiles()] == [(0, 0, 0), (120, 3, 20), (249, 249, 49)]
    for t in far:
        s = g.slot_at(*t)
        assert s >= 0 and hash_lookup(g.view.tile_hash.numpy().reshape(-1, 4), t)[0] == s
    assert g.slot_at(120, 3, 21) == -1


def test_coordinates_and_masks_choose_the_same_tiles_and_slots():
    a, b = grid(), grid()
    m = np.zeros(a.tiles_shape, bool)
    m[3, 1, 2] = m[0, 1, 0] = m[2, 0, 1] = True
    a.set_tiles(m)
    b.set_tiles(np.argwhere(m)[::-1])  # any order, repeats allowed
    np.testing.assert_array_equal(a.active_tiles(), b.active_tiles())
    np.testing.assert_array_equal(a._active, b._active)
    np.testing.assert_array_equal(a.active_mask(), m)


def test_empty_blocks_are_released_and_reused():
    g = TileGrid((0, 0, 0), (100.0, 100.0, 100.0), 0.1, device="cpu")
    g.set_tiles(np.array([[0, 0, 0], [100, 100, 100]]))
    blocks = len(g._leaf)
    g.set_tiles(np.array([[0, 0, 0]]))
    assert g.slot_at(100, 100, 100) == -1 and len(g._top) == 1
    g.set_tiles(np.array([[0, 0, 0], [50, 50, 50]]))
    assert len(g._leaf) == blocks and len(g._top) == 2


def test_kernel_lookup_matches_host_lookup():
    from orrunfx.gas import ops

    g = TileGrid((0, 0, 0), (40.0, 40.0, 40.0), 0.1, device="cpu")
    g.add_field("a")
    g.set_tiles(np.array([[1, 2, 3], [20, 30, 40], [49, 0, 17]]))
    g.set_dense("a", np.zeros(g.shape, np.float32))  # touch dense helpers on a mid-size grid
    out = wp.zeros(g.n_active, dtype=float, device="cpu")
    f = g["a"]
    f.fill_(1.0)
    wp.launch(ops.k_tile_activity, g.n_active, [g.view, 1, f, f, f, f, out], device="cpu")
    assert (out.numpy() > 0).all()


def test_sealed_pockets_per_tile_group_match_one_box_round_everything():
    from orrunfx.gas.tiles import TILE, _pockets_in, sealed_pockets

    g = TileGrid((0, 0, 0), (8.0, 8.0, 8.0), 1 / 8, device="cpu", capacity=8)  # 8 x 8 x 8 tiles
    tiles = np.array([[0, 0, 0], [1, 0, 0], [6, 6, 6], [7, 6, 6], [3, 3, 3]], dtype=np.int32)
    g.set_tiles(tiles)
    g.add_field("kind", wp.int32)
    kind = np.ones(g.capacity * TILE**3, np.int32)  # all FLUID
    for slot, t in zip(g._active, g.active_tiles(), strict=True):
        v = kind[slot * 512:(slot + 1) * 512].reshape(8, 8, 8)
        if tuple(t) in ((6, 6, 6), (3, 3, 3)):  # a hollow solid shell round a fluid pocket (tile 3,3,3 alone)
            v[0], v[-1], v[:, 0], v[:, -1], v[:, :, 0], v[:, :, -1] = 2, 2, 2, 2, 2, 2
    got = sealed_pockets(g, kind)
    ref = sorted(_pockets_in(g, kind, np.asarray(g._active), g.active_tiles()))
    # each pocket is pinned by one voxel of it (which one is the labeller's choice): compare the tiles they lie in
    assert [v // 512 for v in got] == [v // 512 for v in ref] and len(got) == 2
    far = np.array([[0, 0, 0], [7, 7, 7]], dtype=np.int32)  # two single far tiles are two groups
    from orrunfx.gas.tiles import _tile_components

    assert _tile_components(far)[0] == 2 and _tile_components(tiles)[0] == 3
