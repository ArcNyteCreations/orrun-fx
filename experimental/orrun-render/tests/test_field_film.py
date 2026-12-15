"""FR6: film mode on the field. Subsurface and biophysical skin walk inside field stores, per-surface skin values come
from the store's skin tiles (BC6H or f16), and fine relief is made at hit time from detail-recipe tiles (the GPU march
against the CPU reference ``orrunrender.recipe``)."""

import copy
from pathlib import Path

import numpy as np
import pytest

from orrunrender import Camera, Renderer, Scene
from orrunrender import bc6h as B
from orrunrender import field_gpu as G
from orrunrender import field_tiles as FT
from orrunrender import recipe as R
from orrunrender.bench import scenes as S
from orrunrender.scene import FieldInstance, uv_sphere
from orrunrender.skin import PRESETS

DATA = Path(__file__).parent / "data"
REPO = Path(__file__).resolve().parents[3]


# -- BC6H -----------------------------------------------------------------------------------------------------------
def test_bc6h_decoder_golden():
    """512 random blocks, all 32 mode values (14 modes and the reserved ones). The decoder matched a second,
    independent decoder (bimg's, via texture2ddecoder) on 20,000 random blocks to its 8-bit output once that one's
    known endpoint-unquantise slip (it maps 2^(n-1), not 2^n - 1, to 0xFFFF) was emulated; DirectXTex and the spec
    agree with ours there."""
    g = np.load(DATA / "bc6h_golden.npz")
    assert np.array_equal(B.bc6h_decode_bits(g["blocks"]), g["half_bits"])
    reserved = (g["blocks"][:, 0] & 3 >= 2) & np.isin(g["blocks"][:, 0] & 31, [0x13, 0x17, 0x1B, 0x1F])
    assert reserved.any() and (g["half_bits"][reserved] == 0).all()


def test_bc6h_is_the_same_file_as_u1s():
    """The renderer reads what the U1 writer (orrunfx.unified.bc6h) encodes: one codec, two copies."""
    ours = Path(B.__file__).read_text()
    theirs = REPO / "src" / "orrunfx" / "unified" / "bc6h.py"
    if not theirs.exists():
        pytest.skip("Orrun FX source not next to the renderer")
    assert ours == theirs.read_text()


def test_bc6h_round_trip():
    rng = np.random.default_rng(3)
    xy = np.stack(np.meshgrid(np.arange(4), np.arange(4)), -1).reshape(16, 2)
    base = np.array([0.04, 0.7, 0.1]) * np.exp(rng.normal(size=(300, 1, 3)) * 0.8)
    grad = rng.normal(size=(300, 2, 1)) * 0.01  # one gradient for all three: what a line can hold
    t = (base * (1 + (xy[None, :, :, None] * grad[:, None]).sum(2))).astype(np.float32)
    d = B.bc6h_decode(B.bc6h_encode(t))
    rel = np.abs(d - t) / t
    assert np.percentile(rel, 99) < 0.01 and rel.max() < 0.03
    const = np.full((5, 16, 3), [0.0021, 0.73, 1.05], np.float32)
    assert np.abs(B.bc6h_decode(B.bc6h_encode(const)) / const - 1).max() < 2e-3


def test_float_codecs_round_trip():
    rng = np.random.default_rng(4)
    tex = rng.uniform(0, 2, (3, 64, 3)).astype(np.float32)
    for codec, width in (("f16", 3), ("r32f", 1)):
        enc = "skin" if codec == "f16" else "recipe"
        name = "skin_epi" if codec == "f16" else "ridge_phase"
        ch = FT.TileChannel(name, codec, 8, enc, (0.0,) * width)
        back = FT.decode(ch, FT.encode(ch, tex[..., :width]), 3)
        tol = 1e-3 if codec == "f16" else 0.0
        assert np.allclose(back, tex[..., :width], rtol=tol, atol=0)


# -- subsurface and skin on the field --------------------------------------------------------------------------------
def _sky(res=16):
    return Scene(camera=Camera(position=(0, -4, 0), target=(0, 0, 0), fov_deg=30, width=res, height=res),
                 environment=(1.0, 1.0, 1.0), max_bounces=16)


def _centre(img):
    h, w = img.shape[:2]
    return img[h * 3 // 8:h * 5 // 8, w * 3 // 8:w * 5 // 8].reshape(-1, 3).mean(0)


def test_field_subsurface_renders_like_the_mesh(device):
    """The random walk inside a field ball (inside = negative distance) against the same ball as a fine mesh."""
    out = []
    for field in (False, True):
        s = _sky()
        m = s.add_material(albedo=(0.8, 0.45, 0.2), subsurface=1.0, subsurface_radius=(0.3, 0.12, 0.06))
        if field:
            s.add_field("ball", S.field_sphere((0, 0, 0), 0.7, 0.7 / 24), m)
        else:
            s.add_mesh("ball", *uv_sphere((0, 0, 0), 0.7, 64, 128), m)
        out.append(_centre(Renderer(s, device=device).render(128, seed=3)))
    assert np.allclose(out[1], out[0], rtol=0.02), out


def _skin_ball(mat_skin, tile_skin=None, codec="f16"):
    s = _sky()
    s.unit_scale = 0.01  # a 1.4 cm ball
    m = s.add_material(albedo=(0.8, 0.6, 0.5), skin=mat_skin)
    bs = S.field_sphere((0, 0, 0), 0.7, 0.7 / 16)
    if tile_skin is not None:
        p, n = FT.surface_samples(bs, 1)
        e = (tile_skin.melanin, tile_skin.eumelanin, tile_skin.epidermis_mm)
        d = (tile_skin.blood, tile_skin.oxygenation, tile_skin.scatter)
        FT.bake(bs, FT.TileChannel("skin_epi", codec, 8, "skin", e), lambda q, _n: np.tile(e, (len(q), 1)), p, n)
        FT.bake(bs, FT.TileChannel("skin_derm", codec, 8, "skin", d), lambda q, _n: np.tile(d, (len(q), 1)), p, n)
    s.add_field("ball", bs, m)
    return s


def test_skin_tiles_stand_for_the_material(device):
    """A fair-skin material with dark-skin tiles renders as the dark-skin material (same seed: the same walks)."""
    dark = _centre(Renderer(_skin_ball(PRESETS["dark"]), device=device).render(64, seed=1))
    tiles = _centre(Renderer(_skin_ball(PRESETS["fair"], PRESETS["dark"]), device=device).render(64, seed=1))
    fair = _centre(Renderer(_skin_ball(PRESETS["fair"]), device=device).render(64, seed=1))
    assert np.allclose(tiles, dark, atol=2e-3), (tiles, dark)
    assert not np.allclose(fair, dark, atol=0.05)


def test_skin_tiles_need_a_skin_material():
    s = _skin_ball(PRESETS["fair"], PRESETS["dark"])
    bs = s.fields[0].bricks
    with pytest.raises(ValueError, match="skin material"):
        s.add_field("x", bs, s.add_material((0.5, 0.5, 0.5)))


# -- the detail recipe -------------------------------------------------------------------------------------------
def _recipe_ball():
    """A 4 mm ball (millimetre units, 0.25 mm cells, the hero cell) with every recipe channel."""
    bs = S.field_sphere((0, 0, 0), 4.0, 0.25)
    p, n = FT.surface_samples(bs, 1)
    tip = np.array([0.0, -4.0, 1.0])
    FT.bake(bs, FT.TileChannel("ridge_phase", "r32f", 8, "recipe", (0.0,)),
            lambda q, _n: (np.linalg.norm(q - tip, axis=1) / 0.45)[:, None], p, n, fit_for="bilinear")
    for name, val in (("ridge_depth", [0.08]), ("pores", [400, 0.12]), ("relief", [0.04, 0.5]),
                      ("tension_dir", [0.6, 0.0])):
        FT.bake(bs, FT.TileChannel(name, "raw", 8, "recipe", tuple(val), width=len(val)),
                lambda q, _n, v=val: np.tile(v, (len(q), 1)), p, n)
    bs.recipe_singular = np.array([[0.0, -4.0, 0.0, 0.0, -1.0, 0.0, 1.0]])  # a core on the -y pole
    x = np.linspace(-2.0, 2.0, 21)  # C2: a crease across the pole, 0.25 mm deep, 0.3 mm half width
    line = np.stack([x, np.full_like(x, -4.0), np.full_like(x, 0.5)], 1)
    line *= 4.0 / np.linalg.norm(line, axis=1, keepdims=True)
    bs.recipe_creases = {"points": line, "depth_mm": np.full(21, 0.25), "width_mm": np.full(21, 0.3),
                         "start": np.array([0])}
    return bs, p, n


def test_recipe_relief_is_bounded():
    bs, p, n = _recipe_ball()
    h, parts = R.height(bs, p, n, mm_unit=1.0, parts=True)
    H, L = R.bounds(bs, mm_unit=1.0)
    assert h.max() <= 0 and h.min() >= -H.max() - 1e-9
    assert all((v < -1e-4).mean() > 0.002 for v in parts.values())  # every term shows
    assert H.max() == pytest.approx(0.08 + 0.06 + 0.04 + 0.25, abs=2e-3) and L.max() > 1
    # creases: as deep as stated on their line, nothing past their half width, and only bricks they reach pay
    rows = bs.levels[0].find(np.floor((p - bs.origin) / (8 * bs.cell)).astype(np.int64))
    first, count, idx, (a, b, dep, wid) = R.crease_lists(bs, 1.0)
    assert count.sum() and (count > 0).mean() < 0.2
    on = bs.recipe_creases["points"][5:16]
    assert R.h_creases(bs, on, 1.0) == pytest.approx(-0.25, abs=1e-6)
    assert (R.h_creases(bs, on + np.array([0.0, 0.0, 0.35]), 1.0) == 0).all()
    assert np.all(parts["creases"][count[rows] == 0] == 0)
    without = copy.deepcopy(bs)
    without.recipe_creases = None
    Hn, _ = R.bounds(without, mm_unit=1.0)
    assert (H >= Hn).all() and (H > Hn).sum() < 0.3 * len(H)


def test_gpu_relief_hits_lie_on_the_cpu_surface(device):
    """Rays across the ball: where the GPU's displaced march stops, the CPU reference d(x) - h(x) is zero (to
    a micrometre, against relief 0.18 mm deep), and the hits are deeper than the plain field's by -h."""
    bs, _, _ = _recipe_ball()
    xs = np.linspace(-1.5, 1.5, 120)
    o = np.stack([xs, np.full_like(xs, -10.0), np.full_like(xs, 0.5)], 1)
    d = np.tile([0.0, 1.0, 0.0], (len(xs), 1))
    up = G.FieldUpload([FieldInstance("f", bs, np.eye(4)[:3], 0)], device, unit_scale=1e-3)
    assert up.displaced
    t, _, _ = G.trace_rays(up, o, d, device=device)
    plain = copy.deepcopy(bs)
    for k in R.CHANNELS:
        plain.levels[0].tiles.pop(k, None)
        plain.channels.pop(k, None)
    t0, _, _ = G.trace_rays(G.FieldUpload([FieldInstance("f", plain, np.eye(4)[:3], 0)], device, unit_scale=1e-3),
                            o, d, device=device)
    assert np.isfinite(t).all() and (t >= t0 - 1e-4).all() and (t - t0).max() > 0.05
    x = o + d * t[:, None]
    gx = bs.gradient(x)
    gx /= np.linalg.norm(gx, axis=1, keepdims=True)
    g = bs.sample(x) - R.height(bs, x, gx, mm_unit=1.0)
    assert np.abs(g).max() < 3e-3, np.abs(g).max()


def test_relief_fades_under_the_pixel_footprint(device):
    """A far camera (about 0.5 mm a pixel at the ball): the GPU's hits lie on the CPU surface faded by the same footprint,
    and the relief is shallower than up close; at 3 mm a pixel it is gone (the plain field's hits)."""
    bs, _, _ = _recipe_ball()
    xs = np.linspace(-1.5, 1.5, 120)
    o = np.stack([xs, np.full_like(xs, -10.0), np.full_like(xs, 0.5)], 1)
    d = np.tile([0.0, 1.0, 0.0], (len(xs), 1))
    up = G.FieldUpload([FieldInstance("f", bs, np.eye(4)[:3], 0)], device, unit_scale=1e-3)
    t_near, _, _ = G.trace_rays(up, o, d, device=device)
    up.tree.px_angle = 0.075
    t, _, _ = G.trace_rays(up, o, d, device=device)
    x = o + d * t[:, None]
    gx = bs.gradient(x)
    gx /= np.linalg.norm(gx, axis=1, keepdims=True)
    fp = t * 0.075  # the footprint at the hit (mm)
    g = bs.sample(x) - R.height(bs, x, gx, mm_unit=1.0, fp_mm=fp)
    assert np.abs(g).max() < 1e-2, np.abs(g).max()
    assert (t_near - t).mean() > 0.005  # shallower
    up.tree.px_angle = 0.5
    t_far, _, _ = G.trace_rays(up, o, d, device=device)
    assert np.allclose(bs.sample(o + d * t_far[:, None]), 0.0, atol=2e-3)
