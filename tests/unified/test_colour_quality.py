# SPDX-License-Identifier: GPL-3.0-or-later
"""Colour quality study (docs/UNIFIED_FIELD.md "Colour quality"): the even bake grid, the least-squares tile fit,
the block codecs and the per-tile choice, on the small textured cube of test_colour (no downloaded assets)."""

import numpy as np
import pytest
from orrunfx.unified import colour as C
from orrunfx.unified import colour_quality as Q

from test_colour import _cube  # same folder (pytest puts it on the path)


@pytest.fixture(scope="module")
def result():
    return Q.measure([_cube()], test=40_000, steps=(1.0, 0.75, 0.5), lams=(0.3, 3, 30), log=lambda _s: None)


def _row(result, store, step=1.0):
    return next(r for r in result["rows"] if r["store"] == store and r["step"] == step)


def test_bake_grid_is_even_and_reads_the_texture():
    cube = _cube(32)
    origin = np.array([-2.0, -2.0 + 1 / 48, -2.0 + 1 / 80])  # off the faces' diagonals (no point on two triangles)
    p, d, c = Q.raster([cube], 1 / 16, origin)
    # an axis-aligned unit cube: 16 x 16 grid points on each of the 6 faces, each face its own facing
    assert len(p) == 6 * 16 * 16
    assert np.bincount(d, minlength=6).tolist() == [256] * 6
    rng = np.random.default_rng(0)
    i = rng.choice(len(p), 50, replace=False)
    # the colour at a grid point is the texture at that point's UV (the cube's UV map is linear per face)
    s = C.sample([cube], 400_000, rng)
    near = np.argmin(((s.p[None, :, :] - (p[i, None, :] + origin)) ** 2).sum(-1), 1)
    assert np.abs(s.c[near] - c[i]).mean() < 12


def test_blocks_round_trip():
    img = np.arange(5 * 64 * 3, dtype=np.float32).reshape(5, 64, 3)
    np.testing.assert_array_equal(Q.from_blocks(Q.to_blocks(img, 8), 8), img)
    tile = img[0].reshape(8, 8, 3)
    np.testing.assert_array_equal(Q.to_blocks(img, 8)[1].reshape(4, 4, 3), tile[:4, 4:])


def test_codecs_keep_flat_and_two_colour_blocks():
    flat = np.full((1, 16, 3), [200.0, 40.0, 90.0], np.float32)
    assert np.abs(Q.bc7(flat) - flat).max() <= 1
    assert np.abs(Q.bc1(flat) - flat).max() <= 5  # 5-6-5 bits
    two = np.zeros((1, 16, 3), np.float32)
    two[0, 8:] = [250.0, 250.0, 10.0]
    assert np.abs(Q.bc7(two) - two).max() <= 1
    assert np.abs(Q.bc1(two) - two).max() <= 5
    img, nbytes = Q.compress(np.zeros((3, 64, 3), np.float32), 8, "bc7")
    assert img.shape == (3, 64, 3) and nbytes == 3 * 4 * 16
    assert Q.compress(np.zeros((3, 4, 3), np.float32), 2, "rgb8")[1] == 3 * 4 * 3


def test_bc7_beats_bc1_on_a_gradient():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, 16, dtype=np.float32)[None, :, None]
    blocks = (rng.random((200, 1, 3)) * 255) * (1 - t) + (rng.random((200, 1, 3)) * 255) * t
    blocks = blocks.astype(np.float32)
    e1, e7 = (np.abs(f(blocks) - blocks).mean() for f in (Q.bc1, Q.bc7))
    assert e7 < 1.0 < e1 < 12


def test_least_squares_fit_beats_averaging(result):
    for step in (1.0, 0.75, 0.5):
        assert _row(result, "flat 4x4 fitted rgb8", step)["psnr_db"] > _row(result, "flat 4x4 averaged rgb8", step)["psnr_db"]


def test_bytes_and_bits_per_texel(result):
    tiles = _row(result, "flat 4x4 fitted rgb8")["tiles"]
    assert _row(result, "flat 4x4 fitted rgb8")["bytes"] == tiles * 48
    assert _row(result, "flat 4x4 fitted bc7")["bytes"] == tiles * 16
    assert _row(result, "flat 4x4 fitted bc1")["bytes"] == tiles * 8
    for r in result["rows"]:
        assert r["bits_per_texel"] == pytest.approx(8 * r["bytes"] / result["surface_texels"])


def test_adaptive_trades_bytes_for_error(result):
    rows = [r for r in result["rows"] if r["store"].startswith("adaptive")]
    assert [r["lam"] for r in rows] == [0.3, 3, 30]
    sizes = [r["bytes"] for r in rows]
    assert sizes == sorted(sizes, reverse=True)
    for r in rows:
        assert sum(r["share"].values()) == pytest.approx(1.0)
    # the least-error choice is at least as good as any single fixed tile size of the same bricks
    assert rows[0]["psnr_db"] >= _row(result, "flat 4x4 fitted bc7")["psnr_db"] - 0.1


def test_parts_keep_their_own_tiles():
    """Two meshes on top of each other (a cube and a slightly larger one with the texture's colours flipped): with
    a tile set per part each keeps its colours; sharing tiles mixes them."""
    a = _cube()
    b = C.Part(a.points * 1.004, a.tris, a.uv, (255 - a.texture).astype(np.uint8), "shell")
    res = Q.measure([a, b], test=40_000, steps=(1.0,), lams=(3,), log=lambda _s: None)
    own, shared = _row(res, "flat 4x4 fitted rgb8"), _row(res, "flat 4x4 fitted rgb8, parts share tiles")
    assert own["psnr_db"] > shared["psnr_db"] + 6
    assert own["tiles"] > shared["tiles"]


def test_a_point_without_its_own_tile_reads_the_neighbouring_tile():
    p = np.array([[0.5, 0.5, 0.5], [0.5, 0.5, 1.5]], np.float32)  # bricks (0,0,0) and (0,0,1), facing +x
    d = np.zeros(2, np.int16)
    layer = Q.Tiles(1.0, 4).fit(p[:1], d[:1], np.array([[10.0, 20.0, 30.0]], np.float32))
    i, _idx, _w = layer.where(p, d)
    assert i.tolist() == [0, 0]
    np.testing.assert_allclose(layer(p, d), [[10, 20, 30]] * 2, atol=1e-3)
    far = layer.where(np.array([[5.5, 5.5, 5.5]], np.float32), d[:1])[0]
    assert far.tolist() == [-1]
