"""Motion blur of smoke and fire (Volume.velocity): what moves evenly blurs to the mean of its stills."""
from __future__ import annotations

import numpy as np
import pytest

from orrunrender import volume as V
from orrunrender.scene import Camera, Lamp, Scene

VS = 0.05


def puff(shift=(0.0, 0.0, 0.0), fire=False, velocity=None, **k) -> V.Volume:
    """A soft ball of smoke 0.35 m in radius round ``shift``."""
    lo, hi = np.array([-2, -2, -2]), np.array([2, 2, 2])
    tiles = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi, strict=True)], indexing="ij"), -1).reshape(-1, 3)
    if any(shift):
        tiles = np.unique(np.concatenate([tiles, tiles + np.sign(shift).astype(int), tiles + 2 * np.sign(shift).astype(int)]), axis=0)
    loc = np.stack(np.meshgrid(*[np.arange(8)] * 3, indexing="ij"), -1)
    x = (tiles[:, None, None, None] * 8 + loc) * VS
    r = np.linalg.norm(x - np.asarray(shift), axis=-1)
    d = np.clip((0.35 - r) / 0.15, 0, 1).astype(np.float32)
    keep = d.reshape(len(d), -1).max(1) > 0
    tiles, d = tiles[keep], d[keep]
    grids = {"density": V.Grid(tiles, d, VS)}
    if fire:
        grids["flame"] = V.Grid(tiles, d, VS)
        grids["temperature_grid"] = V.Grid(tiles, d * 1500.0, VS)
    if velocity is not None:
        grids["velocity"] = V.Grid(tiles, np.broadcast_to(np.asarray(velocity, np.float32), (*d.shape, 3)).copy(), VS)
    return V.Volume(**grids, density_scale=12.0, color=(0.8, 0.7, 0.6), blackbody=4.0 if fire else 0.0, **k)


def shot(vol, **k) -> Scene:
    s = Scene(camera=Camera(position=(0, -4, 0), target=(0, 0, 0), width=40, height=24, fov_deg=36), max_bounces=2,
              environment=(0.2, 0.25, 0.3), lamps=[Lamp("point", 200.0, position=(1.5, -2, 2), radius=0.1)], **k)
    s.add_volume(vol)
    return s


def film(scene, spp, seed=0):
    from orrunrender.slang.film import FilmRenderer

    r = FilmRenderer(scene)
    try:
        return np.asarray(r.render(spp, seed=seed), float), r.scene_constants() is not None
    finally:
        r.close()


def test_the_bound_covers_where_the_gas_goes():
    """Every place that some moment's lookup finds gas in has a bound at least as high as the gas there."""
    way = np.array([1.1, 0.4, -0.2])
    vol = puff(velocity=way, )
    t = V.upload(vol, 1.0, 0.5)
    still = V.upload(vol, 1.0)
    assert still.vel is None and len(t.dens) > len(still.dens)
    dim, lo = np.array(t.dim), np.array(t.lo)
    maj = t.maj.reshape(dim[::-1])
    rng = np.random.default_rng(1)
    x = rng.uniform(-0.35, 0.35, (4000, 3))
    rho = np.clip((0.35 - np.linalg.norm(x, axis=1)) / 0.15, 0, 1) * 12.0
    for tau in (-0.5, 0.0, 0.5):
        cell = np.floor(((x + way * tau) / VS + 0.5) / 8).astype(int) - lo
        assert (maj[cell[:, 2], cell[:, 1], cell[:, 0]] >= rho * 0.98).all()


def test_gas_without_speed_or_shutter_is_as_before():
    assert not V.moves(puff()) and not V.moves(puff(velocity=(0, 0, 0))) and V.moves(puff(velocity=(1, 0, 0)))
    assert not V.moves(puff(velocity=(1, 0, 0), velocity_scale=0.0))


@pytest.mark.parametrize("fire", [False, True])
def test_moving_gas_equals_the_mean_of_stills(fire):
    way = np.array([0.8, 0.0, 0.4])
    n = 8
    ref = np.mean([film(shot(puff(way * ((k + 0.5) / n - 0.5) * 1.0, fire)), 48, seed=k)[0] for k in range(n)], 0)
    got, _ = film(shot(puff(fire=fire, velocity=way), shutter=1.0), 384, seed=99)
    sharp, _ = film(shot(puff(fire=fire)), 384, seed=98)

    def soft(a):  # 4 x 4 pixels
        return a.reshape(6, 4, 10, 4, 3).mean((1, 3))
    err, was = np.abs(soft(got) - soft(ref)).mean(), np.abs(soft(sharp) - soft(ref)).mean()
    print("off by", err, "without blur", was, "brightness", got.mean() / ref.mean())
    assert abs(got.mean() / ref.mean() - 1) < 0.015
    assert err < 0.12 * was
