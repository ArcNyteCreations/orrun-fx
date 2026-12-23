# SPDX-License-Identifier: GPL-3.0-or-later
"""The black hole and the stars (orrunrender.hole, hole.slang; docs/plans/energy-effects.md E1).

The reference stepping is checked against the bending angle by quadrature and the textbook limits; the film renderer
against the reference (where each pixel ends up on a sky that encodes directions), and its disk against a flat disk
found by integrating the orbit equation u'' + u = 3/2 u^2 (Bruneton 2020's method) instead of stepping."""
from __future__ import annotations

import math

import numpy as np
import pytest

from orrunrender import envmap
from orrunrender.hole import SHADOW, BlackHole, Stars, deflection, impact, trace
from orrunrender.scene import Camera, EnvMap, Scene


def test_far_and_near_bending_match_the_orbit_integral():
    assert deflection(200.0) == pytest.approx(2.0 / 200.0, rel=0.02)  # weak field: 2 r_s / b
    b = np.array([2.7, 3.0, 4.0, 8.0, 30.0, 100.0])
    x = np.stack([np.full(len(b), -4e3), b, 0 * b], -1)
    # aim so that the path's impact parameter is b (1/b^2 = 1/p^2 - 1/r^3)
    out, _, v = trace(x, np.tile([1.0, 0.0, 0.0], (len(b), 1)), stop=4e3)
    assert out.all()
    turned = np.array([deflection(float(q)) for q in impact(x, np.tile([1.0, 0.0, 0.0], (len(b), 1)))])
    got = np.arctan2(-v[:, 1], v[:, 0]) % (2 * math.pi)
    # what is left of the bending outside +-4000 r_s: b / 4000 squared, far under the limit
    assert np.abs(got - turned % (2 * math.pi)) == pytest.approx(0.0, abs=2e-3)


def test_paths_inside_the_shadow_fall_in():
    b = np.array([0.5, 2.0, 0.995 * SHADOW, 1.005 * SHADOW, 3.0])
    x = np.stack([np.full(len(b), -1e3), b, 0 * b], -1)
    out, _, _ = trace(x, np.tile([1.0, 0.0, 0.0], (len(b), 1)))
    assert out.tolist() == [False, False, False, True, True]


def test_settings_are_checked():
    for bad in (dict(radius=0.0), dict(normal=(0, 0, 0)), dict(reach=2.0), dict(inner=5.0, outer=4.0), dict(thickness=0.0)):
        with pytest.raises(ValueError):
            BlackHole(**bad)
    assert BlackHole(normal=(0, 0, 5)).normal == (0.0, 0.0, 1.0)


def test_hole_and_stars_are_saved_with_the_scene(tmp_path):
    sc = Scene(hole=BlackHole(position=(1.0, 2.0, 3.0), turn=0.4, tint=(0.2, 0.5, 1.0)), stars=Stars(density=0.3, seed=9))
    sc.save(tmp_path / "s")
    back = Scene.load(tmp_path / "s")
    assert np.array_equal(back.hole.rows(), sc.hole.rows()) and np.array_equal(back.stars.rows(), sc.stars.rows())


# -- the renderer -----------------------------------------------------------------------------------------------------
W, H = 128, 128


def _direction_sky() -> EnvMap:
    h, w = 512, 1024
    u, v = np.meshgrid((np.arange(w) + 0.5) / w, 1.0 - (np.arange(h) + 0.5) / h)
    d = envmap.uv_to_directions(np.stack([u, v], -1).reshape(-1, 2)).reshape(h, w, 3)
    return EnvMap((d + 1.5).astype(np.float32))


def _rays(cam: Camera):
    """Position and pixel-centre directions, from the camera's own basis."""
    pos, right, up, fwd = (np.asarray(a, np.float64) for a in cam.basis())
    t = math.tan(math.radians(cam.fov_deg) / 2)
    y, x = np.mgrid[0:cam.height, 0:cam.width]
    sx = (2 * (x + 0.5) / cam.width - 1) * t
    sy = (1 - 2 * (y + 0.5) / cam.height) * t * cam.height / cam.width
    d = fwd + sx[..., None] * right + sy[..., None] * up
    return pos, d / np.linalg.norm(d, axis=-1, keepdims=True)


def _film(sc, spp=8, **kw):
    pytest.importorskip("slangpy")
    from orrunrender.slang import FilmRenderer

    r = FilmRenderer(sc, "vulkan", **kw)
    r.render(spp, seed=1)
    return np.asarray(r.image("srgb"), np.float64)


def _view(**kw) -> Camera:
    return Camera(**{**dict(position=(0.0, -30.0, 0.0), target=(0.0, 0.0, 0.0), up=(0.0, 0.0, 1.0), fov_deg=30.0,
                            width=W, height=H), **kw})


def test_film_bends_light_as_the_reference_does():
    cam = _view()
    sc = Scene(camera=cam, hole=BlackHole(disk=False), max_bounces=1)
    sc.env_map = _direction_sky()
    img = _film(sc)
    pos, d = _rays(cam)
    b = impact(np.broadcast_to(pos, d.shape).reshape(-1, 3), d).reshape(H, W)
    dark = img.sum(-1) < 0.05
    # the shadow's area gives its radius to a fraction of a pixel
    edge = lambda m: math.sqrt(m.mean())  # noqa: E731
    assert edge(img.sum(-1) / 4.5 < 0.15) == pytest.approx(edge(b < SHADOW), rel=0.02)
    assert dark[b < 0.95 * SHADOW].all() and not dark[b > 1.05 * SHADOW].any()
    far = b > 3.5  # (nearer, a pixel covers a wide piece of the sky)
    _, _, v = trace(np.broadcast_to(pos, d.shape)[far], d[far], reach=100.0, stop=100.0)
    assert np.abs(img[far] - 1.5 - v).max() < 0.06
    assert np.abs(img[far] - 1.5 - v).mean() < 0.004


def test_disk_matches_a_flat_disk_from_the_orbit_equation():
    """A thin, even, one-colour disk against crossings of its plane found with the orbit equation."""
    from scipy.integrate import solve_ivp

    tilt = math.radians(20.0)
    cam = _view(position=(0.0, -30.0 * math.cos(tilt), 30.0 * math.sin(tilt)), fov_deg=50.0, width=64, height=64)
    hole = BlackHole(inner=3.0, outer=12.0, thickness=0.004, streaks=0.0, falloff=0.0, brightness=1.0, opacity=0.4,
                     reach=400.0)
    img = _film(Scene(camera=cam, hole=hole, max_bounces=1, environment=(0.0, 0.0, 0.0)), spp=64)
    lum = img @ np.array([0.2126, 0.7152, 0.0722])

    def edge(r):
        span = hole.outer - hole.inner
        s = np.clip((r - hole.inner) / (0.05 * span + 0.15), 0, 1)
        return s * s * (3 - 2 * s) * np.clip((hole.outer - r) / (0.55 * span), 0, 1) ** 1.5

    ref = np.zeros((64, 64))
    pos, d = _rays(cam)
    r0 = np.linalg.norm(pos)
    for j, i in np.ndindex(64, 64):
        ray = d[j, i]
        e1 = pos / r0
        t = ray - (ray @ e1) * e1
        e2 = t / np.linalg.norm(t)
        du = -(ray @ e1) / (r0 * np.linalg.norm(t))
        gone = lambda phi, y: y[0] - 1.0  # noqa: E731
        away = lambda phi, y: y[0] - 1e-3  # noqa: E731
        gone.terminal = away.terminal = True
        sol = solve_ivp(lambda phi, y: [y[1], 1.5 * y[0] ** 2 - y[0]], (0, 12.0), [1 / r0, du], rtol=1e-8, atol=1e-10,
                        events=(gone, away), dense_output=True)
        end = sol.t[-1]
        # the plane z = 0: cos(phi) e1.z + sin(phi) e2.z = 0
        p0 = math.atan2(-e1[2], e2[2]) % math.pi
        through = 1.0
        for phi in np.arange(p0, end, math.pi):
            u, up = sol.sol(phi)
            r = 1 / u
            if not hole.inner < r < hole.outer:
                continue
            er = math.cos(phi) * e1 + math.sin(phi) * e2
            ep = -math.sin(phi) * e1 + math.cos(phi) * e2
            v = -up / u**2 * er + r * ep
            mu = abs(v[2]) / np.linalg.norm(v)
            tau = edge(r) * hole.opacity / mu
            ref[j, i] += through * (1 - math.exp(-tau)) * hole.brightness / hole.opacity
            through *= math.exp(-tau)
    # pixels cover a piece of the disk: leave out those where the reference jumps
    gy, gx = np.gradient(ref)
    calm = np.hypot(gx, gy) < 0.08
    assert calm.mean() > 0.7 and (calm & (ref > 0.2)).sum() > 150
    assert np.abs(lum - ref)[calm].mean() < 0.012
    lit = calm & (ref > 0.2)
    assert lum[lit].mean() == pytest.approx(ref[lit].mean(), rel=0.02)


def test_an_object_behind_the_hole_shows_as_a_ring():
    """Objects are bent too: a glowing sphere straight behind the hole becomes an Einstein ring."""
    a, p = np.meshgrid(np.linspace(0, 2 * math.pi, 33), np.linspace(0, math.pi, 17))
    ball = 1.5 * np.stack([np.sin(p) * np.cos(a), np.sin(p) * np.sin(a), np.cos(p)], -1).reshape(-1, 3)
    i = (np.arange(16)[:, None] * 33 + np.arange(32)).ravel()
    faces = np.concatenate([np.stack([i, i + 33, i + 34], 1), np.stack([i, i + 34, i + 1], 1)])
    sc = Scene(camera=_view(), hole=BlackHole(disk=False), max_bounces=1, environment=(0.0, 0.0, 0.0))
    m = sc.add_material(albedo=(0.0, 0.0, 0.0), emission=(1.0, 1.0, 1.0))
    sc.add_mesh("ball", ball + [0.0, 20.0, 0.0], faces, m)
    lit = _film(sc).mean(-1) > 0.3
    y, x = np.nonzero(lit)
    ang = np.arctan2(y - H / 2 + 0.5, x - W / 2 + 0.5)
    assert len(np.unique(np.floor((ang + math.pi) / (2 * math.pi) * 24))) >= 24  # all the way round
    assert not lit[H // 2 - 8:H // 2 + 8, W // 2 - 8:W // 2 + 8].any()  # and dark inside


def test_stars_are_drawn_and_repeat():
    sc = Scene(camera=_view(fov_deg=60.0), stars=Stars(density=2.0), environment=(0.0, 0.0, 0.0), max_bounces=1)
    a = _film(sc, 4)
    assert a.max() > 0.3 > np.median(a)
    assert np.array_equal(a, _film(sc, 4))
    sc.stars = Stars(density=2.0, seed=5)
    assert not np.allclose(a, _film(sc, 4))
