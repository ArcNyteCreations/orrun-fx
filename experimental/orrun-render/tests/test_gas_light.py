# SPDX-License-Identifier: GPL-3.0-or-later
"""Glowing gas found by light samples (volume.slang vol_light) gives the picture that rays alone give, with less noise, and
volumes with colours of their own at every voxel (Volume.color_grid, glow_rgb)."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("slangpy")

from orrunrender.principled import Principled
from orrunrender.scene import Camera, Scene
from orrunrender.volume import Grid, Volume

def _grid(fn, vs=0.05, at=(0.0, 0.0, 0.6), n=2) -> Grid:
    T = np.array([[i, j, k] for i in range(n) for j in range(n) for k in range(n)])
    side = 8 * n * vs
    org = np.array(at) - side / 2 + vs / 2
    v = np.stack(np.meshgrid(*[np.arange(8)] * 3, indexing="ij"), -1)
    return Grid(T, np.stack([fn(org + (t * 8 + v) * vs) for t in T]).astype(np.float32), vs, tuple(org))


def _ball(P, r=0.18, at=(0.1, 0.0, 0.6)):
    return np.clip(1.5 - np.linalg.norm(P - at, axis=-1) / r, 0.0, 1.0)


def _scene(vols, floor=None, lamp=False, size=8):
    sc = Scene(camera=Camera(position=(0, -3, 1.2), target=(0, 0, 0.1), fov_deg=50, width=size, height=size), max_bounces=2)
    sc.environment = (0.0, 0.0, 0.0)
    m = sc.add_material(name="floor", albedo=(0.7, 0.6, 0.5), **(dict(bsdf=floor) if floor else {}))
    s = 1.5
    sc.add_mesh("floor", [(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [(0, 1, 2), (0, 2, 3)], m)
    if lamp:
        sc.add_lamp(name="l", kind="point", position=(1.0, -1.0, 1.0), radius=0.1, power=8.0)
    for v in vols:
        sc.add_volume(v)
    return sc


def _look(sc, light, spp, spectral=False, seed=3):
    from orrunrender.slang import FilmRenderer

    was, FilmRenderer.gas_light = FilmRenderer.gas_light, light
    try:
        r = FilmRenderer(sc, "vulkan", spectral=spectral)
        r.render(spp, seed=seed)
        img = np.asarray(r.image("srgb"), np.float64)
        assert r.vol_light == light
        r.close()
        return img
    finally:
        FilmRenderer.gas_light = was


def _glow(**kw):
    return Volume(_grid(lambda P: 2.0 * _ball(P)), glow=6.0, glow_color=(0.2, 0.5, 1.0), glow_color2=(1.0, 0.6, 0.3), **kw)


def _fire():
    return Volume(_grid(lambda P: 1.0 * _ball(P)), _grid(lambda P: 1800.0 * _ball(P)), _grid(_ball), temperature=300.0, blackbody=20.0)


def _soot():
    return Volume(_grid(lambda P: 0.5 * _ball(P)), _grid(lambda P: 1500.0 * np.minimum(3.0 * _ball(P), 1.0)), _grid(lambda P: 0.3 * _ball(P)), temperature=300.0,
                  blackbody=20.0, soot=True)


CASES = {
    "soot_fire": lambda: (_scene([_soot()]), False),
    "glow": lambda: (_scene([_glow()]), False),
    "glow_spectral": lambda: (_scene([_glow()]), True),
    "fire_on_gloss": lambda: (_scene([_fire()], Principled(metallic=0.5, roughness=0.35)), False),
    "with_a_lamp": lambda: (_scene([_glow()], lamp=True), False),
    "two_and_colours": lambda: (_scene([_glow(), Volume(_grid(lambda P: 3.0 * _ball(P, at=(-0.2, 0, 0.5))), glow_rgb=_grid(
        lambda P: _ball(P, at=(-0.2, 0, 0.5))[..., None] * np.array([4.0, 1.0, 0.2]) * (P[..., 2:] > 0.5)))]), False),
}


@pytest.mark.parametrize("case", CASES)
def test_light_samples_agree_with_rays(case):
    sc, spectral = CASES[case]()
    k = 6 if case in ("fire_on_gloss", "soot_fire") else 1  # one run of a fire is 1.4 % noise, too much to check 2 %; over four seeds both agree to 0.2 %
    a, b = _look(sc, True, 8192 * k, spectral), _look(sc, False, 16384 * k, spectral, seed=9)
    lit = b[3:]  # the floor and the gas in front of it
    assert lit.mean() > 0.003
    assert a[3:].mean((0, 1)) == pytest.approx(lit.mean((0, 1)), rel=0.02, abs=0.01 * lit.mean())
    assert np.abs(a[3:] - lit).mean() < 0.05 * lit.mean()


def test_light_samples_are_cleaner():
    fine = dict(vs=0.025, n=4)
    sc = _scene([Volume(_grid(lambda P: 0.5 * _ball(P), **fine), glow=6.0)])
    sc.camera = Camera(position=(0, -1.5, 0.3), target=(0, -0.5, 0.0), fov_deg=20, width=6, height=6)  # the floor alone
    ref = _look(sc, True, 4096)
    err = [np.sqrt(np.mean((_look(sc, on, 64, seed=5) - ref) ** 2)) for on in (True, False)]
    assert err[0] < 0.45 * err[1]


def test_colours_at_every_voxel_match_the_same_colour_for_all():
    lamp = dict(lamp=True)
    c = (0.8, 0.4, 0.1)
    one = Volume(_grid(lambda P: 6.0 * _ball(P)), color=c, glow=2.0, glow_color=(1.0, 0.5, 0.2), glow_color2=(1.0, 0.5, 0.2))
    all_ = Volume(_grid(lambda P: 6.0 * _ball(P)), color_grid=_grid(lambda P: np.broadcast_to(c, (*P.shape[:-1], 3))),
                  glow_rgb=_grid(lambda P: 12.0 * _ball(P)[..., None] * np.array([1.0, 0.5, 0.2])))
    for spectral in (False, True):
        a, b = (_look(_scene([v], **lamp), True, 4096, spectral) for v in (one, all_))
        assert a.mean((0, 1)) == pytest.approx(b.mean((0, 1)), rel=0.02)


def test_soot_is_bounded_without_smoke():
    """A fire whose smoke is turned off (density_scale 0) still has soot that absorbs: the renderer's bound on how
    much gas a ray meets has to cover it."""
    from dataclasses import replace

    from orrunrender.volume import SOOT_K, upload

    vol = replace(_soot(), density_scale=0.0)
    most = max(float(np.max(b)) for b in np.asarray(upload(vol, 1.0).maj)[None])
    assert most >= 0.3 * 0.9 * SOOT_K
