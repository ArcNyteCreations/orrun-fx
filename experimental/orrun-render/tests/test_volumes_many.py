# SPDX-License-Identifier: GPL-3.0-or-later
"""Several volumes in one scene and their free glow (volume.py, volume.slang vol_run_many / vol_glow;
docs/plans/energy-effects.md E2): two that overlap are the sum of both, and a glow is its colour times its depth."""
from __future__ import annotations

import numpy as np
import pytest

from orrunrender.scene import MAX_VOLUMES, Camera, Scene
from orrunrender.volume import Grid, Volume


def _cube(val, n=2, vs=0.0625, at=(0.0, 0.0, 0.0)) -> Grid:
    tiles = np.array([[i, j, k] for i in range(n) for j in range(n) for k in range(n)])
    side = n * 8 * vs
    return Grid(tiles, np.full((len(tiles), 8, 8, 8), val, np.float32), vs, tuple(a - side / 2 + vs / 2 for a in at))


def _look(vols, spp=256, size=8, spectral=False, env=(0.0, 0.0, 0.0), lamp=None, bounces=8, fov=8.0):
    pytest.importorskip("slangpy")
    from orrunrender.slang import FilmRenderer

    sc = Scene(camera=Camera(position=(0, -4, 0), target=(0, 0, 0), fov_deg=fov, width=size, height=size), max_bounces=bounces)
    sc.environment = env
    if lamp:
        sc.add_lamp(**lamp)
    for v in vols:
        sc.add_volume(v)
    r = FilmRenderer(sc, "vulkan", spectral=spectral)
    r.render(spp, seed=2)
    return np.asarray(r.image("srgb"), np.float64).mean((0, 1))


BLACK = dict(color=(0.0, 0.0, 0.0))  # it only absorbs, by 1 per unit density


@pytest.mark.parametrize("spectral", [False, True])
def test_light_through_two_volumes_is_the_product(spectral):
    # 1 m of 0.5 and, inside it on a finer lattice, 0.5 m of 1.2
    a, b = Volume(_cube(0.5), **BLACK), Volume(_cube(1.2, vs=0.03125), **BLACK)
    got = _look([a, b], env=(1.0, 1.0, 1.0), spp=512, spectral=spectral, fov=3.0)
    assert got == pytest.approx(np.exp(-0.5 - 0.6), rel=0.03)


def test_two_halves_scatter_as_one_whole():
    look = dict(color=(0.8, 0.6, 0.4), anisotropy=0.3)
    kw = dict(env=(0.3, 0.3, 0.3), lamp=dict(kind="point", power=60.0, position=(1.0, -1.0, 1.0), radius=0.1), spp=512, size=16, fov=16.0)
    one = _look([Volume(_cube(2.0), **look)], **kw)
    two = _look([Volume(_cube(1.0), **look), Volume(_cube(0.5), density_scale=2.0, **look)], **kw)
    assert two == pytest.approx(one, rel=0.03)


@pytest.mark.parametrize("spectral", [False, True])
def test_a_glow_is_its_colour_times_the_depth(spectral):
    v = Volume(_cube(0.0), glow_grid=_cube(1.0), glow_from="glow", glow=2.0, glow_color=(1.0, 0.0, 0.0), glow_color2=(0.2, 0.5, 1.0))
    assert _look([v], spectral=spectral, fov=3.0) == pytest.approx([0.433, 0.98, 1.96], rel=0.04)  # (it fades over a voxel at its faces, through the first colour)
    w = Volume(_cube(0.5), glow=2.0, glow_color=(0.0, 0.0, 0.0), glow_color2=(0.4, 0.4, 0.4), **BLACK)  # half way up the ramp
    # 0.5 x 2 x 0.2 a metre, through what it absorbs by 0.5 a metre
    assert _look([w], spectral=spectral, fov=3.0) == pytest.approx(0.2 * (1 - np.exp(-0.5)) / 0.5, rel=0.04)


def test_a_glow_beside_smoke():
    glow = Volume(_cube(0.0, at=(0.0, 1.0, 0.0)), glow_grid=_cube(1.0, at=(0.0, 1.0, 0.0)), glow_from="glow", glow=1.0,
                  glow_color2=(1.0, 1.0, 1.0))
    smoke = Volume(_cube(0.7, vs=0.05, at=(0.0, -0.5, 0.0)), **BLACK)
    assert _look([glow, smoke], fov=3.0) == pytest.approx(np.exp(-0.7 * 0.8), rel=0.05)


def test_volumes_are_checked_and_saved(tmp_path):
    with pytest.raises(ValueError):
        Volume(_cube(1.0), glow_from="nothing")
    sc = Scene()
    for _ in range(MAX_VOLUMES):
        sc.add_volume(Volume(_cube(1.0, n=1), glow=1.0, glow_from="glow", glow_grid=_cube(2.0, n=1)))
    with pytest.raises(ValueError):
        sc.add_volume(Volume(_cube(1.0, n=1)))
    sc.save(tmp_path / "s")
    back = Scene.load(tmp_path / "s")
    assert len(back.volumes) == MAX_VOLUMES
    assert np.array_equal(back.volumes[3].glow_grid.blocks, sc.volumes[3].glow_grid.blocks) and back.volumes[3].glow == 1.0
