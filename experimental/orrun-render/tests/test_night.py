# SPDX-License-Identifier: GPL-3.0-or-later
"""The night sky (orrunrender.night, slang/night.slang; docs/plans/night-sky-and-move.md): the star data and the sky's
turning against known places in the sky, the moons' phases and light against geometry, the film renderer against the
numpy sky."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from orrunrender import look, night
from orrunrender.scene import Camera, Scene

LUM = np.array([0.2126, 0.7152, 0.0722])


def _moon(**kw):
    return {"azimuth": 0.0, "elevation": 30.0, "size": 8.0, "surface": "smooth", "glow": 0.0, "dark_side": 0.0, **kw}


def _altaz(d):
    return math.degrees(math.asin(d[2])), math.degrees(math.atan2(d[0], d[1])) % 360.0


def test_the_sky_turns_as_seen_from_a_latitude():
    pole = night.sky_matrix(52.0, 123.0).T @ night.radec(0.0, 90.0)
    assert np.allclose(pole, night.direction(0.0, 52.0), atol=1e-9)
    m = night.sky_matrix(40.0, 100.0)
    assert _altaz(m.T @ night.radec(100.0, 10.0)) == pytest.approx((60.0, 180.0), abs=1e-6)  # south, 90 - 40 + 10 up
    assert _altaz(m.T @ night.radec(190.0, 0.0)) == pytest.approx((0.0, 90.0), abs=1e-6)  # rises due east
    # a textbook case (Meeus, example 13.b): Venus from Washington, hour angle 64.352133, declination -6.719892
    v = night.sky_matrix(38.921389, 64.352133).T @ night.radec(0.0, -6.719892)
    assert _altaz(v) == pytest.approx((15.1249, 68.0337 + 180.0), abs=1e-3)


def test_earths_stars_are_where_they_should_be():
    d, mag, bv = night.earth_stars()
    sirius = night.radec(101.287, -16.716)
    assert mag[0] == pytest.approx(-1.44) and math.degrees(math.acos(min(d[0] @ sirius, 1.0))) < 0.01
    assert 4500 < (mag <= 6.0).sum() < 5600  # what a dark sky shows, both halves
    red, blue = night.star_colour(1.85), night.star_colour(-0.03)  # Betelgeuse, Rigel
    assert red[0] > 1.5 * red[2] and blue[2] > blue[0] and red @ LUM == pytest.approx(1.0)


def test_invented_stars_follow_the_seed_and_a_real_skys_numbers():
    a, ma, _ = night.star_list({"seed": 4, "faintest": 6.0})
    b, mb, _ = night.star_list({"seed": 4, "faintest": 7.0})
    assert np.array_equal(a, b[:len(a)]) and np.array_equal(ma, mb[:len(ma)])  # fainter ones are added, none moves
    assert not np.allclose(a[:50], night.star_list({"seed": 5, "faintest": 6.0})[0][:50])
    real = (night.earth_stars()[1] <= 6.0).sum()
    assert len(a) == pytest.approx(real, rel=0.15) and ma.max() <= 6.0 + 1e-6


def test_every_cell_lists_the_stars_that_reach_it():
    d, _, _ = night.star_list({"faintest": 6.0})
    first, numbers = night._cells(d, night.STAR_MOST)  # noqa: SLF001
    rng = np.random.default_rng(0)
    k = rng.integers(0, len(d), 4000)
    off = rng.normal(size=(4000, 3))
    q = d[k] + off / np.linalg.norm(off, axis=1, keepdims=True) * night.STAR_MOST * rng.random((4000, 1))
    c = night.cube_cell(q / np.linalg.norm(q, axis=1, keepdims=True))
    assert all(k[i] in numbers[first[c[i]]:first[c[i] + 1]] for i in range(4000))


@pytest.mark.parametrize("phase, lit", [(0.0, 0.0), (0.25, 0.5), (0.5, 1.0), (0.625, 0.853553)])
def test_the_lit_part_of_a_moon_is_its_phase(phase, lit):
    m = _moon(phase=phase, relief=0.0)
    right, up, c = night.moon_frame({**night.MOON, **m})
    g = (np.arange(400) + 0.5) / 200.0 - 1.0
    x, y = np.meshgrid(g, g)
    on = np.hypot(x, y) < 0.995
    s = math.sin(math.radians(4.0))
    d = c * np.sqrt(1.0 - s * s * (x * x + y * y))[..., None] + s * (x[..., None] * right + y[..., None] * up)
    v = night.radiance({"stars": False, "haze": 0.0, "moons": [m]}, d[on]) @ LUM
    assert (v > 1e-3).mean() == pytest.approx(lit, abs=0.03)
    if phase == 0.25:  # a first quarter's right half
        assert v[x[on] > 0.1].mean() > 100.0 * v[x[on] < -0.1].mean() + 0.1


def test_moons_light_the_scene_by_what_was_asked():
    n = {"moons": [_moon(name="a", light=0.5, elevation=60.0), _moon(name="b", light=2.0, elevation=40.0),
                   _moon(name="set", light=9.0, elevation=-20.0)]}
    first, second = night.lamps(n, False)
    assert (first["kind"], first["name"], first["power"], first["size"]) == ("sun", "moon b", 2.0, 8.0)
    assert second["kind"] == "area" and np.linalg.norm(second["position"]) == pytest.approx(night.FAR)
    assert [x["kind"] for x in night.lamps(n, True)] == ["area", "area"]
    assert len(night.lamps({**n, "below_horizon": True}, True)) == 3
    sc = Scene()
    look.apply_look(sc, {"world": {"kind": "const", "color": (0, 0, 0)}, "night": n})
    assert sc.night["moons"][1]["name"] == "b" and [x.kind for x in sc.lamps] == ["sun", "area"]
    assert json.loads(json.dumps(sc.night)) == sc.night


def test_a_night_is_saved_with_the_scene(tmp_path):
    sc = Scene(night=night.plain({"seed": 3, "moons": [_moon()]}))
    sc.save(tmp_path / "s")
    back = Scene.load(tmp_path / "s")
    assert back.night == sc.night
    a, b = night.arrays(sc.night), night.arrays(back.night)
    assert all(np.array_equal(a[k], b[k]) for k in a)


# -- the renderer -----------------------------------------------------------------------------------------------------
W, H = 192, 128
SKY = {"seed": 2, "faintest": 6.5, "brightness": 30.0, "size": 0.09, "milky_way": 3.0, "latitude": 40.0, "turn": 30.0, "haze": 0.7,
       "moons": [_moon(phase=0.34, surface="cratered", glow=1.0, tilt=25.0, seed=1),
                 _moon(azimuth=12.0, elevation=38.0, size=3.0, phase=0.6, surface="lava", color2=(3.0, 0.6, 0.1), glow=0.5),
                 _moon(azimuth=-14.0, elevation=24.0, size=4.0, surface="banded", roll=30.0)]}


def _scene(n, spp_scene=None):
    cam = Camera(position=(0, 0, 0), target=tuple(night.direction(0.0, 30.0)), fov_deg=44.0, width=W, height=H)
    return Scene(camera=cam, environment=(0.0, 0.0, 0.0), night=night.plain(n), **(spp_scene or {}))


def _reference(sc, k=3):
    """The numpy sky through the camera, ``k`` x ``k`` rays a pixel."""
    cam = sc.camera
    _, right, up, fwd = (np.asarray(a, np.float64) for a in cam.basis())
    t = math.tan(math.radians(cam.fov_deg) / 2)
    y, x = np.mgrid[0:H * k, 0:W * k]
    d = fwd + ((2 * (x + 0.5) / (W * k) - 1) * t)[..., None] * right + ((1 - 2 * (y + 0.5) / (H * k)) * t * H / W)[..., None] * up
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    v = night.radiance(sc.night, d.reshape(-1, 3), 2 * t / W)
    return v.reshape(H, k, W, k, 3).mean((1, 3))


def _blocks(a, n=8):
    return a.reshape(H // n, n, W // n, n, 3).mean((1, 3))


def test_film_draws_the_numpy_sky():
    pytest.importorskip("slangpy")
    from orrunrender.slang import FilmRenderer

    sc = _scene(SKY)
    r = FilmRenderer(sc, "vulkan")
    got, ref = np.asarray(r.render(48, seed=1))[..., :3], _reference(sc)
    assert ref.max() > 0.5
    # by blocks, so the pixel filter's spread and the few samples a star gets don't count
    err = np.abs(_blocks(got) - _blocks(ref)).mean() / _blocks(ref).mean()
    assert err < 0.03


@pytest.mark.parametrize("sun_taken", [False, True])
def test_a_moon_lights_a_floor_by_what_was_asked(sun_taken):
    """The first moon is a sun lamp, the next a far disc: both bring the asked W/m2."""
    pytest.importorskip("slangpy")
    from orrunrender.slang import FilmRenderer

    cam = Camera(position=(0.0, 0.0, 3.0), target=(0.0, 0.01, 0.0), fov_deg=20.0, width=16, height=16)
    n = night.plain({"stars": False, "moons": [_moon(name="a", light=2.0, elevation=40.0, light_color=(1.0, 1.0, 1.0))]})
    sc = Scene(camera=cam, environment=(0.0, 0.0, 0.0), night=n)
    floor = sc.add_material(albedo=(0.5, 0.5, 0.5))
    P = np.array([[-9, -9, 0], [9, -9, 0], [9, 9, 0], [-9, 9, 0]], np.float32)
    sc.add_mesh("floor", P, np.array([[0, 1, 2], [0, 2, 3]], np.int32), material=floor)
    sc.lamps = [look.lamp_from_look(x) for x in night.lamps(n, sun_taken)]
    got = np.asarray(FilmRenderer(sc, "vulkan").render(256, seed=2))[..., :3].mean()
    assert got == pytest.approx(0.5 / math.pi * 2.0 * math.sin(math.radians(40.0)), rel=0.02)


@pytest.mark.parametrize("sun_taken", [False, True])
def test_a_mirror_shows_the_moon_as_the_camera_sees_it(sun_taken):
    """The lamp that carries a moon's light is far brighter than its face; a mirror shows the face."""
    pytest.importorskip("slangpy")
    from orrunrender.principled import Principled
    from orrunrender.slang import FilmRenderer

    n = night.plain({"stars": False, "moons": [_moon(name="a", light=2.0, elevation=45.0, size=10.0, brightness=1.0)]})
    c = np.asarray(night.direction(n["moons"][0]["azimuth"], 45.0), float)
    down = c * [1, 1, -1]
    sc = Scene(camera=Camera(position=tuple(-3 * down), target=(0, 0, 0), fov_deg=20.0, width=32, height=32), environment=(0, 0, 0), night=n)
    chrome = sc.add_material(albedo=(1.0, 1.0, 1.0), bsdf=Principled(metallic=1.0, roughness=0.0))
    P = np.array([[-90, -90, 0], [90, -90, 0], [90, 90, 0], [-90, 90, 0]], np.float32)
    sc.add_mesh("floor", P, np.array([[0, 1, 2], [0, 2, 3]], np.int32), material=chrome)
    sc.lamps = [look.lamp_from_look(x) for x in night.lamps(n, sun_taken)]
    got = np.asarray(FilmRenderer(sc, "vulkan").render(32, seed=2))[..., :3]
    seen = night.radiance(n, c[None], math.radians(20 / 32)).mean()
    assert got[12:20, 12:20].mean() == pytest.approx(seen, rel=0.3)
