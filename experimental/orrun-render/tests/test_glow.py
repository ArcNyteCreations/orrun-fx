# SPDX-License-Identifier: GPL-3.0-or-later
"""Things that glow (orrunrender.glow, glow.slang; docs/plans/energy-effects.md E2)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from orrunrender import glow
from orrunrender.glow import EnergySurface, Glows
from orrunrender.scene import Camera, Scene, quad, uv_sphere


def _film(sc, spp=8, seed=1, **attrs):
    pytest.importorskip("slangpy")
    from orrunrender.slang import FilmRenderer

    r = type("Film", (FilmRenderer,), attrs)(sc, "vulkan")
    r.render(spp, seed=seed)
    return np.asarray(r.image("srgb"), np.float64)


def _scene(size=48, floor=True, **cam) -> Scene:
    sc = Scene(camera=Camera(**{**dict(position=(0.0, -5.0, 2.5), target=(0.0, 0.0, 0.3), fov_deg=45.0, width=size,
                                       height=size), **cam}), max_bounces=1)
    if floor:
        sc.add_mesh("floor", *quad((-4.0, -4.0, 0.0), (8.0, 0.0, 0.0), (0.0, 8.0, 0.0)), sc.add_material(albedo=(0.6, 0.6, 0.6)))
    return sc


def test_values_are_checked():
    with pytest.raises(ValueError):
        Glows.points(np.zeros((3, 3)), [1.0, 2.0])
    with pytest.raises(ValueError):
        Glows.points([[0.0, np.nan, 0.0]], 1.0)
    with pytest.raises(ValueError):
        Glows.curves(np.zeros((5, 3)), [2, 2], 0.1)
    with pytest.raises(ValueError):
        EnergySurface(np.zeros((3, 3)), [[0, 1, 3]])
    assert len(Glows.points(np.zeros((3, 3)), [0.1, 0.0, 0.2])) == 2  # the one of no size goes
    c = Glows.curves(np.arange(15.0).reshape(5, 3), [2, 3], 0.1)
    assert len(c) == 3 and c.a[1].tolist() == [6, 7, 8]  # pieces inside each curve only


def test_the_stand_ins_keep_the_power():
    rng = np.random.default_rng(0)
    g = Glows.points(rng.normal(size=(5000, 3)), 0.001, emission=rng.random((5000, 3)))
    px = glow.proxies([g], [])
    assert len(px) <= glow.MAX_PROXIES
    assert sum(p[2] for p in px) == pytest.approx((math.pi * g.area()[:, None] * g.emission).sum(0), rel=1e-5)
    one = glow.proxies([Glows.points([[1.0, 2.0, 3.0]], 0.2, emission=(1.0, 0.5, 0.0))], [])
    assert len(one) == 1 and one[0][0] == pytest.approx((1, 2, 3)) and np.abs(np.linalg.eigvalsh(one[0][1] @ one[0][1].T)) == pytest.approx(0.04)
    assert glow.proxies([Glows.points([[0.0, 0.0, 0.0]], 1.0)], []) == []  # nothing shines


def test_particles_and_curves_show_where_they_are():
    sc = _scene(96, floor=False, position=(0.0, -5.0, 0.0), target=(0.0, 0.0, 0.0), fov_deg=53.13)  # 5 units wide
    sc.add_points([[-1.0, 0.0, 1.0]], 0.5, emission=(2.0, 0.0, 0.0))
    sc.add_curves([[0.0, 0.0, -1.0], [2.0, 0.0, -1.0]], [2], 0.25, emission=(0.0, 2.0, 0.0))
    img = _film(sc, 16)
    px = (5.0 / 96) ** 2
    assert img[..., 0].sum() * px / 2.0 == pytest.approx(math.pi * 0.25 * 1.049, rel=0.03)  # (seen from 5 away, off the axis)
    assert img[..., 1].sum() * px / 2.0 == pytest.approx(2.0 * 0.5 + math.pi * 0.0625, rel=0.06)
    assert img[28, 28, 0] == pytest.approx(2.0, rel=1e-3) and img[67, 67, 1] == pytest.approx(2.0, rel=1e-3)


def test_motion_smears_a_spark_and_keeps_its_light():
    def spark(shutter):
        sc = _scene(96, floor=False, position=(0.0, -5.0, 0.0), target=(0.0, 0.0, 0.0), fov_deg=53.13)
        sc.add_points([[0.0, 0.0, 0.0]], 0.2, emission=(1.0, 1.0, 1.0), velocity=(4.0, 0.0, 0.0))
        sc.shutter = shutter
        return _film(sc, 64)[..., 0]

    still, blurred = spark(0.0), spark(0.5)
    wide = lambda im: np.flatnonzero(im.sum(0) > 0.02).size * 5.0 / 96  # noqa: E731
    assert wide(still) == pytest.approx(0.4, abs=0.12)
    assert wide(blurred) == pytest.approx(2.4, abs=0.15)  # 4 a frame, open for half of it
    assert blurred.sum() == pytest.approx(still.sum(), rel=0.05)


@pytest.mark.parametrize("what", ["few", "burst", "beam", "shield"])
def test_glowing_things_light_the_scene(what):
    """The stand-ins' light on the floor against paths that find the glowing things themselves."""
    sc = _scene(24, position=(0.0, -0.01, 6.0), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0), fov_deg=60.0)
    rng = np.random.default_rng(3)
    if what == "few":
        sc.add_points([[-1.0, 0.0, 0.7], [1.0, 0.5, 0.5]], 0.2, emission=[(6.0, 3.0, 1.0), (1.0, 3.0, 6.0)])
    elif what == "burst":
        sc.add_points(rng.normal(size=(1500, 3)) * 0.35 + [0.0, 0.0, 1.5], 0.015, colour=(0.0, 0.0, 0.0), emission=(20.0, 12.0, 4.0))
    elif what == "beam":
        sc.add_curves([[-1.5, 0.0, 0.8], [1.5, 0.3, 0.8]], [2], 0.08, emission=(2.0, 5.0, 9.0))
    else:
        sc.add_energy(*uv_sphere((0.0, 0.0, 1.4), 0.9, 24, 48), brightness=1.0, scale=0.5)
    a, ref = _film(sc, 128), _film(sc, 3072, seed=5, sharp_pdf=-1.0)
    # the floor beside what glows, in blocks of 6 x 6 pixels round the frame
    blocks = lambda im: im.reshape(4, 6, 4, 6, 3).mean((1, 3))  # noqa: E731
    A, B = blocks(a), blocks(ref)
    ring = np.ones((4, 4), bool)
    ring[1:3, 1:3] = False
    assert A[ring].mean(0) == pytest.approx(B[ring].mean(0), rel=0.05)
    # (a shield's rim sends more light sideways than its stand-ins, which shine evenly)
    assert np.abs(A[ring] / B[ring] - 1.0).mean() < (0.25 if what == "shield" else 0.1)


def test_dull_particles_are_lit_and_cast_shadows():
    sc = _scene(48)
    sc.add_lamp("area", power=200.0, position=(0.0, 0.0, 4.0), size=(0.2, 0.2))
    bare = _film(sc, 16)
    sc.add_points([[0.0, 0.0, 1.0]], 0.3, colour=(0.9, 0.1, 0.1))
    img = _film(sc, 16)
    assert (img[..., 0] > 2.0 * img[..., 1]).sum() > 30  # the red ball
    assert ((img.sum(-1) < 0.2 * bare.sum(-1)) & (bare.sum(-1) > 0.1)).sum() > 15  # its shadow


@pytest.mark.parametrize("kind", glow.PATTERNS)
def test_the_shader_draws_the_pattern(kind):
    """A flat sheet seen square on: every pixel against ``glow.level_at``."""
    sc = _scene(64, floor=False, position=(0.0, 0.0, 5.0), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0), fov_deg=2.0)
    s = 5.0 * math.tan(math.radians(1.0))
    v, t = quad((-1.0, -1.0, 0.0), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0))
    e = sc.add_energy(v, t, pattern=kind, scale=0.12, amount=0.8, sharpness=2.0, change=0.7, seed=3, rim=0.0,
                      brightness=1.0, colour=(1.0, 0.0, 0.0), colour2=(0.0, 1.0, 0.0), hits=[[0.0, 0.0, 0.0, 0.05, 0.01, 2.0]])
    img = _film(sc, 32)
    y, x = np.mgrid[0:64 * 4, 0:64 * 4]
    p = np.stack([((x + 0.5) / 256 * 2 - 1) * s, (1 - (y + 0.5) / 256 * 2) * s, 0.0 * x], -1)
    lv, pat = glow.level_at(e, p, np.broadcast_to([0.0, 0.0, 1.0], p.shape), 1.0, p)
    ref = np.stack([lv * (1 - pat), lv * pat], -1).reshape(64, 4, 64, 4, 2).mean((1, 3))
    assert np.abs(img[..., :2] - ref).mean() < 0.02 * max(ref.mean(), 0.2) + 0.012


def test_a_sheet_lets_through_hides_and_bends():
    v, t = quad((-1.0, 0.0, -1.0), (2.0, 0.0, 0.0), (0.0, 0.0, 2.0))

    def look(**kw):
        sc = _scene(48, floor=False, position=(0.0, -5.0, 0.0), target=(0.0, 0.0, 0.0), fov_deg=20.0)
        sc.add_points([[0.0, 3.0, 0.0]], 0.4, emission=(1.0, 1.0, 1.0))
        if kw:
            sc.add_energy(v, t, **{**dict(pattern="even", rim=0.0, brightness=0.0), **kw})
        return _film(sc, 16)[..., 0]

    bare = look()
    assert look(opacity=0.0) == pytest.approx(bare, abs=0.06)
    assert look(opacity=0.75)[24, 24] == pytest.approx(0.25, abs=0.01)
    assert look(lights=False, brightness=0.5, colour=(1.0, 0.0, 0.0), colour2=(1.0, 0.0, 0.0))[24, 24] == pytest.approx(1.5, abs=0.01)
    bent = look(distortion=0.2, scale=0.3)
    assert np.abs(bent - bare).sum() > 20.0
    assert bent.max() == pytest.approx(1.0, abs=0.01)


def test_glows_are_saved_with_the_scene(tmp_path):
    sc = _scene()
    sc.add_points([[0.0, 0.0, 1.0]], 0.1, emission=(1.0, 2.0, 3.0), lightgroup="magic")
    sc.add_energy(*uv_sphere((0.0, 0.0, 1.0), 0.5, 8, 12), pattern="cells", opacity=0.2)
    sc.save(tmp_path / "s")
    back = Scene.load(tmp_path / "s")
    assert back.light_groups() == ["magic"]
    assert np.array_equal(back.glows[0].emission, sc.glows[0].emission)
    assert back.energy[0].pattern == "cells" and np.array_equal(back.energy[0].rows(0, 0), sc.energy[0].rows(0, 0))


def test_the_first_hit_passes_see_them():
    """Depth, normal and colour of a particle in front of nothing, as the EXR's passes and the denoiser take them."""
    from orrunrender.scene import Camera, Scene
    from orrunrender.slang import FilmRenderer
    from orrunrender.slang.aov import layers_of

    sc = Scene()
    sc.camera = Camera(position=(0.0, -4.0, 0.0), target=(0.0, 0.0, 0.0), up=(0.0, 0.0, 1.0), fov_deg=40.0, width=16, height=16)
    sc.add_points([[0.0, 0.0, 0.0]], 0.8, colour=(0.2, 0.5, 0.7), emission=(3.0, 2.0, 1.0))
    r = FilmRenderer(sc, "vulkan", passes=True)
    try:
        r.render(2, seed=0, _image=False)
        ly = layers_of(r, 2, 0)
    finally:
        r.close()
    assert ly.passes["Depth"][0][8, 8, 0] == pytest.approx(3.2, abs=0.05)
    assert ly.passes["Normal"][0][8, 8, 1] < -0.98
    assert ly.passes["DiffCol"][0][8, 8] == pytest.approx([0.2, 0.5, 0.7], abs=0.01)
    assert ly.passes["Depth"][0][0, 0, 0] > 1e5  # (nothing there)
    assert ly.passes["Emit"][0][8, 8] == pytest.approx([3.0, 2.0, 1.0], rel=0.01)


def test_a_lens_pulls_the_picture_towards_its_middle_without_a_seam():
    """A ball in front of a far spot of light: bent by the stated angle at its strongest, by nothing in the middle and at the outline."""
    ball = uv_sphere((0.0, 0.0, 0.0), 1.0, 96, 192)

    def spot(x, z, lens):
        """How far aside (in x) the light at depth z beside the ball shows, seen square on."""
        sc = _scene(96, floor=False, position=(0.0, -400.0, 0.0), target=(0.0, 0.0, 0.0), fov_deg=math.degrees(2 * math.atan(1.2 / 400)))
        sc.add_points([[x, z, 0.0]], 0.06, emission=(1.0, 1.0, 1.0))
        if lens:
            sc.add_energy(*ball, pattern="even", rim=0.0, brightness=0.0, lens=lens)
        img = _film(sc, 16)[..., 0]
        cols = ((np.arange(96) + 0.5) / 96 * 2 - 1) * 1.2 * (400 + z) / 400
        return float((img.sum(0) * cols).sum() / max(img.sum(), 1e-9)), float(img.sum())

    assert spot(0.0, 3.0, 0.05)[0] == pytest.approx(0.0, abs=0.02)
    s = 3 ** -0.5  # a ray this far out is bent the most, half at each wall
    z = 4.0
    c = (1 - s * s) ** 0.5
    way = 0.025 * 2 * c + 0.05 * (z - c)  # inside the ball by the first half, after it by both
    x, light = spot(s - way, z, 0.05)  # (weak enough that the light shows once, not as a ring)
    assert light > 0 and x == pytest.approx(s, abs=0.03)
    assert spot(1.1, z, 0.2)[0] == pytest.approx(spot(1.1, z, 0.0)[0], abs=1e-3)  # past the outline: untouched


def test_colours_per_vertex_are_the_same_as_sheets_of_each_colour():
    """One sheet with a tint against two sheets with colours of their own, and a wall lit by them."""
    red, blue = (1.0, 0.1, 0.02), (0.05, 0.2, 0.9)

    def scene(tinted: bool):
        sc = _scene(40, position=(0.0, -4.0, 1.0), target=(0.0, 0.0, 0.9))
        halves = [quad((x, 0.0, 0.4), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)) for x in (-1.0, 0.0)]
        kw = dict(brightness=2.0, amount=0.0, rim=0.0, opacity=0.5)
        if tinted:
            (v0, t0), (v1, t1) = halves
            sc.add_energy(np.concatenate([v0, v1]), np.concatenate([t0, np.asarray(t1) + len(v0)]), colour=(1.0, 1.0, 1.0),
                          colour2=(1.0, 1.0, 1.0), tint=np.repeat([red, blue], [len(v0), len(v1)], 0), **kw)
        else:
            for (v, t), c in zip(halves, (red, blue), strict=True):
                sc.add_energy(v, t, colour=c, colour2=c, **kw)
        return sc

    a, b = (glow.proxies([], scene(k).energy) for k in (True, False))
    assert sum(p[2] for p in a) == pytest.approx(sum(p[2] for p in b), rel=1e-5)
    one, two = (_film(scene(k), spp=16) for k in (True, False))
    assert np.abs(one - two).mean() < 0.01 and np.abs(one[14:22, 12:18] - two[14:22, 12:18]).max() < 0.02
    floor = one[-8:]
    assert floor[:, :16, 0].mean() > floor[:, -16:, 0].mean() and floor[:, -16:, 2].mean() > floor[:, :16, 2].mean()  # each half lights its side


def test_a_tint_is_checked_and_packs_exactly_enough():
    v, t = quad((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    with pytest.raises(ValueError):
        EnergySurface(v, t, tint=np.zeros((3, 3)))
    c = np.array([[0.0, 0.001, 4.0], [1.0, 2.0, 3.0], [0.5, 0.25, 0.125], [4.0, 4.0, 4.0]])
    e = EnergySurface(v, t, tint=c)
    q = e.packed_tint().astype(np.float64)
    g = np.floor(q[:, 1] / 4096.0)
    back = (np.stack([q[:, 0], g, q[:, 1] - 4096.0 * g], 1) / 4095.0) ** 2 * e.brightest()
    assert np.abs(back - c).max() < 0.002
    assert EnergySurface(v, t).rows(0, 0)[6, 1] == 0.0 and not EnergySurface(v, t).packed_tint().any()
