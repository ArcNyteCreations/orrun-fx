"""FR2: surface material tiles on the unified field (orrunrender.field_tiles, field_gpu.field_shade, render.py).

The decoders must equal the U1 writer's bit for bit; the stand-in bake must give back an analytic material; the
Warp read on a field hit must equal the CPU reference read (own tile, neighbour fallback, seam blend, normal frame);
and a field object with tiles must render exactly like the same object whose material holds those values, in the
path tracer, the spectral path tracer and the real-time cache path."""
from pathlib import Path

import numpy as np
import pytest

from orrunrender import Renderer
from orrunrender import field as F
from orrunrender import field_gpu as G
from orrunrender import field_tiles as FT
from orrunrender.bench import field_materials as FM
from orrunrender.bench import scenes as S
from orrunrender.principled import Principled
from orrunrender.scene import FieldInstance, Scene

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


def rays_at(bs, n=3000, seed=0):
    return FM.probe_rays(bs, n, seed)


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


@pytest.mark.parametrize("seam,filt", [(1.0, "bilinear"), (0.8, "bilinear"), (1.0, "clamped"), (1.0, "bspline"),
                                       (1.0, "catmull-rom")])
def test_warp_reads_equal_the_cpu_reference(device, ball, seam, filt):
    up = G.FieldUpload([FieldInstance("b", ball, np.eye(3, 4))], device, seam=seam, filt=filt)
    o, d = rays_at(ball)
    out = G.shade_rays(up, o, d, device=device)
    hit = np.isfinite(out["t"])
    assert hit.mean() > 0.3 and (out["ok"][hit] == 1).all()
    x = o[hit] + d[hit] * out["t"][hit, None]
    g = ball.gradient(x)  # the CPU twin of the kernel's smooth normal
    nl = g / np.linalg.norm(g, axis=1, keepdims=True)
    away = FT.second_facing(nl)[1] < 0.97  # leave out hits within float noise of a facing tie
    for name, key, cols, tol in (("colour", "colour", slice(0, 3), 2e-3), ("roughmetal", "roughmetal", slice(0, 2), 2e-3),
                                 ("occlusion", "roughmetal", slice(2, 3), 2e-3)):
        ref = FT.read(ball, name, x, nl, seam, filt=filt)
        assert np.abs(ref - out[key][hit][:, cols])[away].max() < tol, name
    ref = FT.read(ball, "normal", x, nl, seam, filt=filt)
    ang = np.degrees(np.arccos(np.clip((ref * out["normal"][hit]).sum(1), -1, 1)))
    # the stand-in ball keeps fewer bricks than U1 does: where the normal's stencil lands in a missing (diagonal)
    # brick the GPU extends its brick linearly and the CPU reads the coarser level (0.45 deg apart at most)
    gap = np.zeros(len(x), bool)
    for k in range(8):
        s = np.array([2 * (k & 1) - 1, 2 * ((k >> 1) & 1) - 1, 2 * ((k >> 2) & 1) - 1]) * F.SMOOTH_H
        gap |= ball.levels[0].find(np.floor((x - ball.origin) / ball.cell_at(0) / F.BRICK + s / F.BRICK)
                                   .astype(np.int64)) < 0
    assert ang[away & ~gap].max() < 0.2 and ang[away].max() < 0.6 and gap.mean() < 0.01


def test_axis_frame_normals_read_the_same_on_gpu_and_cpu(device):
    """FR3 ``normal-axis`` tiles (the true normal in the facing's axes, as U1's mesh import now bakes them): the
    kernel's read equals the CPU reference's and gives back the engraved normals as well as the FR2 frame does."""
    bs = S.field_sphere((0.0, 0.0, 0.0), 0.4, 1 / 40)
    p, n = FT.surface_samples(bs, 3)
    ch, fn = FM.CHANNELS["normal"]
    FT.bake(bs, FT.TileChannel(**{**ch.__dict__, "encoding": "normal-axis"}), fn, p, n)
    q, m = FT.surface_samples(bs, 2)
    nn = FT.read(bs, "normal", q, m)
    ang = np.degrees(np.arccos(np.clip((nn * FM.engraved(q, m)).sum(1), -1, 1)))
    assert ang.mean() < 1.6 and np.percentile(ang, 99) < 9.0
    up = G.FieldUpload([FieldInstance("b", bs, np.eye(3, 4))], device)
    o, d = rays_at(bs)
    out = G.shade_rays(up, o, d, device=device)
    hit = np.isfinite(out["t"])
    x = o[hit] + d[hit] * out["t"][hit, None]
    g = bs.gradient(x)
    nl = g / np.linalg.norm(g, axis=1, keepdims=True)
    away = FT.second_facing(nl)[1] < 0.97
    ref = FT.read(bs, "normal", x, nl)
    ang = np.degrees(np.arccos(np.clip((ref * out["normal"][hit]).sum(1), -1, 1)))
    assert np.percentile(ang[away], 99) < 0.2


def test_missing_tile_reads_the_nearest_neighbour(device):
    """A brick that lost its tile for a facing reads the nearest neighbour's tile of that facing, on both sides."""
    bs = S.field_sphere((0.0, 0.0, 0.0), 0.4, 1 / 40)
    p, n = FT.surface_samples(bs, 2)
    FT.bake(bs, FT.TileChannel("colour", "raw", 8, "srgb"), FM.colour, p, n)
    lv = bs.levels[0]
    o = np.array([[0.003, 0.002, 1.0]])
    d = np.array([[0.0, 0.0, -1.0]])
    t, _, _ = G.trace_rays(G.FieldUpload([FieldInstance("b", bs, np.eye(3, 4))], device), o, d, device=device)
    x = o + d * t[:, None]
    # drop the +z tile of the hit's brick (the others are re-laid without it)
    top = lv.find(np.floor((x - bs.origin) / (8 * bs.cell)).astype(int))[0]
    tex = FT.texels(bs, "colour").copy()
    keep = np.ones(lv.ntiles, bool)
    keep[FT.tile_index(bs, [top], [4])[0]] = False
    lv.facing[top] &= ~np.uint8(1 << 4)
    pop = np.array([bin(i).count("1") for i in range(64)])[lv.facing.astype(int)]
    lv.tile_first = (np.cumsum(pop) - pop).astype(np.uint32)
    lv.tiles["colour"] = np.rint(tex[keep]).astype(np.uint8)
    lv.__dict__.get("_decoded", {}).clear()
    up = G.FieldUpload([FieldInstance("b", bs, np.eye(3, 4))], device)
    out = G.shade_rays(up, o, d, device=device)
    x = o + d * out["t"][:, None]
    nl = bs.gradient(x)
    nl /= np.linalg.norm(nl)
    ref = FT.read(bs, "colour", x, nl)
    assert out["ok"][0] == 1 and np.allclose(ref, out["colour"], atol=2e-3)
    assert FT.tile_index(bs, [top], [4])[0] == -1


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


def flat_tiles(bs, rgb8, rough=None, metal=None):
    """Every tile one colour (and roughness/metal): the object must then look exactly like its material."""
    bs = F.from_arrays(F.to_arrays(bs))
    p, n = FT.surface_samples(bs, 2)
    FT.bake(bs, FT.TileChannel("colour", "raw", 4, "srgb"), lambda q, m: np.tile(rgb8, (len(q), 1)), p, n)
    if rough is not None:
        FT.bake(bs, FT.TileChannel("roughmetal", "raw", 4, "linear", (128.0, 0.0, 0.0), 2),
                lambda q, m: np.tile([rough * 255, metal * 255], (len(q), 1)), p, n)
    return bs


@pytest.mark.parametrize("mode", ["path", "spectral", "cache"])
def test_flat_tiles_render_like_the_material(device, mode):
    """A Cornell-box ball whose tiles all hold one colour, roughness and metal renders like the ball whose
    Principled material holds them (same seed: the difference is the tile read alone)."""
    rgb8 = np.array([200.0, 90.0, 40.0])
    lin = tuple(FT.srgb_to_linear(rgb8 / 255.0))
    kw = {"cache": True} if mode == "cache" else {"spectral": True} if mode == "spectral" else {}
    imgs = []
    ball = S.field_sphere((0.35, -0.3, 0.3), 0.3, 0.3 / 24)
    for tiles in (False, True):
        s = S.cornell(40, 40, max_bounces=4)
        s.meshes = [m for m in s.meshes if m.name != "short_box"]
        m = s.add_material(lin if not tiles else (0.5, 0.5, 0.5),
                           bsdf=Principled(roughness=0.3 if not tiles else 0.9, metallic=0.25 if not tiles else 0.0))
        s.add_field("ball", flat_tiles(ball, rgb8, 0.3, 0.25) if tiles else ball, m)
        r = Renderer(s, device=device, **kw)
        img = r.render(16, seed=3)
        imgs.append(r.image("srgb") if mode == "spectral" else img)
    a, b = imgs
    assert abs(b.mean() / a.mean() - 1) < 0.003
    assert np.abs(a - b).max() < 0.03  # 8-bit roughness/metal (0.3 -> 76.5/255) is the only difference


def test_normal_tiles_shade_and_stay_above_the_surface(device, ball):
    """Normal tiles change the shading (not the silhouette), and no glossy ray leaves under the surface: the
    render keeps no black rim (pixels that hit the ball are never pure black under a bright sky)."""
    s = Scene(environment=(1.0, 1.0, 1.0), max_bounces=3)
    s.camera.position, s.camera.target, s.camera.width, s.camera.height = (0.0, -1.6, 0.0), (0, 0, 0), 40, 40
    m = s.add_material((0.6, 0.6, 0.6), bsdf=Principled(roughness=0.15))
    s.add_field("b", ball, m)
    r = Renderer(s, device=device)
    img = r.render(16, seed=1)
    flat = F.from_arrays(F.to_arrays(ball))
    del flat.channels["normal"], flat.levels[0].tiles["normal"]
    s.fields[0].bricks = flat
    img2 = Renderer(s, device=device).render(16, seed=1)
    lum = img.mean(2)
    inside = img2.mean(2) < 0.99  # the ball (the sky is 1)
    assert np.abs(img - img2)[inside].mean() > 0.005  # the engraving shows
    assert lum[inside].min() > 0.02


def test_main_facing_missing_reads_the_second_facing(device):
    """With no tile of the main facing near (the bake picked facings by the source mesh's normal), the second
    facing's tile is read, on both sides (and where neither is near, the material's value: ok = 0)."""
    bs = S.field_sphere((0.0, 0.0, 0.0), 0.4, 1 / 40)
    p, n = FT.surface_samples(bs, 2)
    keep = FT.facing_of(n) != 4  # nothing baked for +z
    FT.bake(bs, FT.TileChannel("colour", "raw", 8, "srgb"), FM.colour, p[keep], n[keep])
    up = G.FieldUpload([FieldInstance("b", bs, np.eye(3, 4))], device)
    o, d = rays_at(bs, 4000, seed=4)
    out = G.shade_rays(up, o, d, device=device)
    hit = np.isfinite(out["t"])
    x = o[hit] + d[hit] * out["t"][hit, None]
    nl = bs.gradient(x)
    nl /= np.linalg.norm(nl, axis=1, keepdims=True)
    up_z = FT.facing_of(nl) == 4
    ref = FT.read(bs, "colour", x, nl)
    found = ~np.isnan(ref[:, 0])
    assert (up_z & found).sum() > 20
    away = FT.second_facing(nl)[1] < 0.97
    assert np.array_equal(out["ok"][hit] == 1, found)
    assert np.abs(ref - out["colour"][hit])[found & away].max() < 2e-3
