"""FR2: surface material tiles on the unified field (orrunrender.field_tiles).

The decoders must equal the U1 writer's bit for bit; the stand-in bake must give back an analytic material; tiles
round-trip through arrays and scenes. How tiles render on Slang is in test_slang.py."""
from pathlib import Path

import numpy as np
import pytest

from orrunrender import field as F
from orrunrender import field_tiles as FT
from orrunrender.bench import field_materials as FM
from orrunrender.bench import scenes as S
from orrunrender.principled import Principled
from orrunrender.scene import Scene

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def ball():
    """A field ball with the bench's analytic colour, roughness/metal, occlusion and engraved normals."""
    bs = S.field_sphere((0.0, 0.0, 0.0), 0.4, 1 / 40)
    p, n = FT.surface_samples(bs, 3)
    for name in ("colour", "roughmetal", "normal"):
        ch, fn = FM.CHANNELS[name]
        FT.bake(bs, FT.TileChannel(**ch.__dict__), fn, p, n)
    FT.bake(bs, FT.TileChannel("occlusion", "raw", 4, "linear", (255.0,), 1),
            lambda q, m: (160 + 90 * np.sin(9 * q[:, 2]))[:, None], p, n)
    return bs


def test_decoders_equal_the_u1_writer():
    z = np.load(DATA / "bc_u1_golden.npz")  # U1's blocks.py encode/decode of random, flat and extreme blocks
    assert np.array_equal(FT.bc7_decode(z["bc7"]).astype(np.float32), z["dec7"])
    assert np.array_equal(FT.bc5_decode(z["bc5"]), z["dec5"])


def test_bc7_refuses_modes_other_than_6():
    blk = np.zeros((1, 16), np.uint8)
    blk[0, 0] = 1  # mode 0
    with pytest.raises(ValueError, match="mode"):
        FT.bc7_decode(blk)


def test_block_layout_is_row_major_by_block():
    """An 8x8 tile is four 4x4 blocks row-major; decode puts texel (u, v) at v * 8 + u."""
    z = np.load(DATA / "bc_u1_golden.npz")
    ch = FT.TileChannel("colour", "bc7", 8, "srgb")
    tex = FT.decode(ch, z["bc7"][:8], 2)
    dec = z["dec7"][:8].reshape(2, 2, 2, 4, 4, 3)  # tile, block row, block col, y, x
    assert np.array_equal(tex[1].reshape(8, 8, 3)[4:, :4], dec[1, 1, 0])
    assert np.array_equal(tex[0].reshape(8, 8, 3)[:4, 4:], dec[0, 0, 1])


def test_bake_gives_back_the_analytic_material(ball):
    p, n = FT.surface_samples(ball, 2)
    got = FT.read(ball, "colour", p, n)
    want = FM.colour(p, n)
    assert not np.isnan(got).any()
    psnr = FM._psnr(FM._enc(got), want)
    assert psnr > 29, psnr  # measured 30.4: texel = cell, and the stripes change over about two texels
    nn = FT.read(ball, "normal", p, n)
    ang = np.degrees(np.arccos(np.clip((nn * FM.engraved(p, n)).sum(1), -1, 1)))
    assert ang.mean() < 1.6 and np.percentile(ang, 99) < 9.0  # measured 1.23 mean, 7.3 p99 (rings 2.9 texels apart)


def test_tiles_round_trip_through_arrays_and_scenes(tmp_path, ball):
    back = F.from_arrays(F.to_arrays(ball))
    assert back.channels.keys() == ball.channels.keys()
    for k in ball.channels:
        assert np.array_equal(back.levels[0].tiles[k], ball.levels[0].tiles[k])
    s = Scene()
    with pytest.raises(ValueError, match="Principled"):
        s.add_field("x", ball, s.add_material((0.5, 0.5, 0.5)))
    s.add_field("x", ball, s.add_material((0.5, 0.5, 0.5), bsdf=Principled()))
    s.save(tmp_path / "sc")
    got = Scene.load(tmp_path / "sc").fields[0].bricks
    assert np.array_equal(got.levels[0].facing, ball.levels[0].facing)
    assert np.array_equal(got.levels[0].tiles["normal"], ball.levels[0].tiles["normal"])


