# SPDX-License-Identifier: GPL-3.0-or-later
"""The gas tile index (docs/plans/sims-gas-b2a.md): the hash of active tiles and each slot's 26-neighbour table
find exactly the slots the host finds, in the engine and in the Warp grid cloth reads, for stencil lookups, back-traces that leave the tile by
more than one tile, tiles far apart and the multigrid levels; and the index grows with the tiles, not the space
between them."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from orrunfx.gas.grid import GridView, TileGrid, index
from orrunfx.gas.tiles import NBR, OFFSETS, build_hash, hash_lookup, tile_hash

wp.config.quiet = True

# voxel offsets: the 6- and 26-voxel stencils, the flux scheme's two-voxel reach, a whole tile, and back-traces of
# 9-20 voxels (more than one tile away from the home tile)
STEPS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1), (2, 0, 0), (0, -2, 0), (1, 1, 1),
         (-1, -1, -1), (8, 0, 0), (-8, 8, -8), (8, 8, 8), (9, 0, 0), (0, -12, 3), (-16, 16, 0), (20, -20, 20), (0, 0, 0)]


def _tiles():
    """Tiles at domain edges and corners, a dense clump (all stencil neighbours active) and tiles far apart."""
    clump = np.stack(np.meshgrid(np.arange(10, 13), np.arange(4, 7), np.arange(2, 5), indexing="ij"), -1).reshape(-1, 3)
    edges = np.array([[0, 0, 0], [1, 0, 0], [49, 24, 9], [48, 24, 9], [0, 24, 0], [30, 12, 9], [31, 13, 8], [29, 11, 9]])
    return np.concatenate([clump, edges])


def test_hash_finds_every_tile_and_nothing_else():
    rng = np.random.default_rng(1)
    coords = np.unique(rng.integers(0, 400, (3000, 3)), axis=0)
    slots = rng.permutation(len(coords)).astype(np.int32)
    for hcap in (8192, 16384):  # tight and loose
        t = build_hash(coords, slots, hcap)
        np.testing.assert_array_equal(hash_lookup(t, coords), slots)
        missing = coords + np.array([400, 0, 0])
        assert (hash_lookup(t, missing) == -1).all()
        np.testing.assert_array_equal(build_hash(coords, slots, hcap), t)  # same tiles in, same table out


def test_hash_matches_the_kernels_hash():
    c = np.array([[0, 0, 0], [1, 2, 3], [1249, 1249, 249], [7, 0, 65535]])
    h = tile_hash(c)
    # independent integer arithmetic of gas.slang tile_hash
    for (x, y, z), hv in zip(c.tolist(), h.tolist(), strict=True):
        v = (x * 0x9E3779B1 + y * 0x85EBCA77 + z * 0xC2B2AE3D) & 0xFFFFFFFF
        v ^= v >> 15
        v = (v * 0x2C1B3C6D) & 0xFFFFFFFF
        v ^= v >> 12
        assert v == hv


def test_neighbour_table_follows_adds_and_removes():
    g = TileGrid((0, 0, 0), (16.0, 8.0, 3.2), 0.04, device="cpu")
    rng = np.random.default_rng(2)
    tiles = _tiles()
    for _ in range(6):
        keep = tiles[rng.random(len(tiles)) < 0.7]
        g.set_tiles(keep)
        act = g.active_tiles()
        for s, t in zip(g._active, act, strict=True):  # reference: the hash, not the host blocks
            nb = t + OFFSETS
            inside = np.all((nb >= 0) & (nb < np.array(g.tiles_shape)), axis=1)
            want = np.where(inside, hash_lookup(g._hash, nb), -1)
            np.testing.assert_array_equal(g._nbr[s], want)
        free = np.setdiff1d(np.arange(g.capacity), g._active)
        assert (g._nbr[free] == -1).all() and g._nbr.shape == (g.capacity, NBR)
        np.testing.assert_array_equal(hash_lookup(g._hash, act), g._active)


@wp.kernel
def _probe(g: GridView, steps: wp.array(dtype=wp.vec3i), m: int, out: wp.array(dtype=wp.int32)):
    t = wp.tid()
    tile, v = g.slot_coord[g.active[t // 512]], t % 512
    i, j, k = tile[0] * 8 + (v >> 6), tile[1] * 8 + ((v >> 3) & 7), tile[2] * 8 + (v & 7)
    for q in range(m):
        o = steps[q]
        out[t * m + q] = index(g, i + o[0], j + o[1], k + o[2])


def test_neighbours_in_empty_blocks_are_inactive():
    """A tile on the edge of a 16^3-tile block whose neighbour block holds no tile, while every block row is in use
    and the last one is full: the neighbour must read -1, not a slot from another block."""
    g = TileGrid((0, 0, 0), (51.2, 51.2, 51.2), 0.1, device="cpu")  # 64^3 tiles, 4^3 blocks
    singles = np.array([[15, 15, 15], [0, 0, 20], [0, 20, 0], [20, 0, 0], [0, 20, 20], [20, 20, 0], [20, 0, 20]])
    full = 48 + np.stack(np.meshgrid(*([np.arange(16)] * 3), indexing="ij"), -1).reshape(-1, 3)
    g.set_tiles(np.concatenate([singles, full]))
    assert len(g._leaf) == len(g._top) == 8
    s = g.slot_at(15, 15, 15)
    np.testing.assert_array_equal(g._nbr[s][[13, 26]], [s, -1])  # itself, and (16, 16, 16) in an empty block
    assert g.slots_of([[16, 16, 16]])[0] == -1


def test_warp_lookup_matches_host():
    g = TileGrid((0, 0, 0), (16.0, 8.0, 3.2), 0.04, device="cpu")
    g.set_tiles(_tiles())
    st = np.array(STEPS, np.int32)
    out = wp.zeros(g.threads * len(st), dtype=wp.int32, device="cpu")
    wp.launch(_probe, g.threads, [g.view, wp.array(st, dtype=wp.vec3i, device="cpu"), len(st), out], device="cpu")
    ijk = g.voxel_coords()
    want = g.voxel_index((ijk[:, None, :] + st[None]).reshape(-1, 3))
    np.testing.assert_array_equal(out.numpy(), want)


def _vk():
    vk = pytest.importorskip("orrunfx.gas.vk")
    from orrunfx.core import vulkan_backend

    if not vulkan_backend.pick().usable:
        pytest.skip("no Vulkan device (hardware or lavapipe)")
    return vk


def test_kernel_lookup_matches_host_on_the_sim_device():
    """index() (neighbour table near home, hash further away) and index_n() (neighbour table only) against the host
    lookup, after several tile changes (so the partial uploads are what the kernels read)."""
    vk = _vk()
    r = vk.Runner()
    try:
        g = vk.VkGrid(r, (0, 0, 0), (16.0, 8.0, 3.2), 0.04)
        rng = np.random.default_rng(3)
        tiles = _tiles()
        st = np.array(STEPS, np.int32)
        near = np.all(np.abs(st) <= 8, axis=1)
        for it in range(4):
            g.set_tiles(tiles[rng.random(len(tiles)) < 0.8] if it < 3 else tiles)
            n = g.threads * len(st)
            a, b = r.buffer(4 * n), r.buffer(4 * n)
            pl = r.plan()
            pl.add("gas_fill", n, p=(a,), s=(0.0,))
            pl.add("gas_probe_index", g.threads, g.addr, p=(r.buffer(0, st.ravel()), a, b), i=(len(st),))
            pl.run()
            ijk = g.voxel_coords()
            want = g.voxel_index((ijk[:, None, :] + st[None]).reshape(-1, 3)).reshape(-1, len(st))
            got = a.to_numpy().view(np.int32)[:n].reshape(-1, len(st))
            got_n = b.to_numpy().view(np.int32)[:n].reshape(-1, len(st))
            np.testing.assert_array_equal(got, want)
            np.testing.assert_array_equal(got_n[:, near], want[:, near])
        assert g.upload_bytes > 0  # later changes went up as partial uploads
    finally:
        r.close()


def test_multigrid_tables_match_the_hash():
    vk = _vk()
    from orrunfx.gas.settings import Channel, GasSettings, Source

    s = vk.VkGasSolver(GasSettings(lo=(-0.5, -0.5, 0), hi=(6.5, 0.5, 1.0), dx=0.04),
                       [Channel("density"), Channel("temperature", decay=0.6, threshold=0.5)])
    try:
        s.sources = [Source(transform=(x, 0, 0.15, 0, 0, 0, 1), size=(0.12,) * 3, values={"density": 1.0,
                     "temperature": 300.0}) for x in (0.0, 6.0)]
        for _ in range(3):
            s.step(1 / 48)
        fine = s.grid
        assert len(s.pressure.levels) >= 2
        for lvl in s.pressure.levels:
            cg = lvl.grid
            parent = cg._dev.d["parent"][1]
            child = cg._dev.d["child"][1].reshape(-1, 8)
            np.testing.assert_array_equal(parent[fine._active], hash_lookup(cg._hash, fine.active_tiles() >> 1))
            kids = (2 * cg.active_tiles()[:, None, :] + vk.CHILDREN[None]).reshape(-1, 3)
            want = np.where(np.all(kids < np.array(fine.tiles_shape), axis=1), hash_lookup(fine._hash, kids), -1)
            np.testing.assert_array_equal(child[cg._active].ravel(), want)
            fine = cg
    finally:
        s.close()


def test_index_grows_with_tiles_not_with_the_space_between_them():
    """Two campfires 1 km apart on a diagonal (the box map was ~100 MB here): the device index stays small, and a
    small change uploads only the entries that changed."""
    g = TileGrid((0, 0, 0), (1000.0, 1000.0, 200.0), 0.1, device="cpu")
    a = g.tiles_in_box((10.0, 10.0, 0.0), (12.0, 12.0, 4.0))
    b = g.tiles_in_box((960.0, 980.0, 150.0), (962.0, 982.0, 154.0))
    g.set_tiles(np.concatenate([a, b]))
    assert g.device_index_bytes() < 100_000
    vk = _vk()
    r = vk.Runner()
    try:
        v = vk.VkGrid(r, (0, 0, 0), (1000.0, 1000.0, 200.0), 0.1, capacity=512)
        v.set_tiles(np.concatenate([a, b]))
        v.upload_bytes = 0
        v.set_tiles(np.concatenate([a, b, b.max(axis=0, keepdims=True) + np.array([0, 0, 2])]))  # one tile more
        assert 0 < v.upload_bytes < 2_000
        assert v.device_index_bytes() < 1_000_000
    finally:
        r.close()


def test_unique_tiles_in_a_box_and_by_key_agree():
    """Marking tiles in the box they span gives what sorting their keys gives, grown or not, and far-flung ones too."""
    from orrunfx.gas.tiles import OFFSETS, key_tiles, tile_keys, unique_tiles

    rng = np.random.default_rng(3)
    for spread, n in ((3, 5), (12, 400), (4000, 60)):  # the last takes the sorted way
        c = rng.integers(-spread, spread, (n, 3))
        assert (unique_tiles(c) == np.unique(c, axis=0)).all()
        near = (c[:, None, :] + OFFSETS[None]).reshape(-1, 3)
        assert (unique_tiles(c, grow=1) == key_tiles(np.unique(tile_keys(near)))).all()
    assert unique_tiles(np.zeros((0, 3), int), grow=1).shape == (0, 3)
