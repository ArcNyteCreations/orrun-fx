"""Moving wrinkles (field_tiles.WRINKLES): three sets of bump, roughness and colour changes on a skin drawn on its mesh,
added by how far the shell's vertices say each set is in (ShellMap.crease)."""

import numpy as np
import pytest

from orrunrender import Camera, Scene
from orrunrender import field_tiles as FT
from orrunrender.bench import scenes as S
from orrunrender.principled import Principled
from orrunrender.scene import uv_sphere
from orrunrender.shell import ShellMap

pytestmark = pytest.mark.slow  # five minutes on a processor, nearly all of it the film program being compiled

GREY = np.array([0.5, 0.4, 0.3])  # linear, at rest
RED = np.array([0.7, 0.2, 0.1])  # ... with the first set all in
BLUE = np.array([0.2, 0.3, 0.6])  # ... with the second


def _srgb(x):
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def _tilt(n, k):
    """Unit normals ``n`` with waves of depth ``k`` along x."""
    v = n + k * np.sin(40.0 * n[:, 2:3]) * np.array([[0.0, 0.0, 1.0]])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _bake(bs, name, fn, encoding):
    raw = encoding != "physical"
    p, n = FT.surface_samples(bs, 3)
    codec = "raw" if raw else "f16"
    FT.bake(bs, FT.TileChannel(name, codec, 8, encoding, (0.0, 0.0, 0.0)), fn, p, n)


def _axis_xy(v, n):
    a = np.array(FT.AXES)[FT.facing_of(n) // 2]
    r = np.arange(len(n))
    return np.stack([v[r, a[:, 0]], v[r, a[:, 1]]], 1)


def _ball(colour=GREY, rough=0.5, bump=0.0, sets=()):
    """A ball of plain tiles; ``sets``: (colour, roughness, bump) each wrinkle set turns them into."""
    bs = S.field_sphere((0, 0, 0), 0.7, 0.7 / 16)
    _bake(bs, "colour", lambda p, n: np.tile(255.0 * _srgb(np.asarray(colour)), (len(p), 1)), "srgb")
    _bake(bs, "roughmetal", lambda p, n: np.tile([255.0 * rough, 0.0, 0.0], (len(p), 1)), "linear")
    _bake(bs, "normal", lambda p, n: _tilt(n, bump), "normal-axis")
    for k, (c, r, b) in enumerate(sets):
        _bake(bs, FT.WRINKLES[k], lambda p, n, r=r, b=b: np.c_[
            _axis_xy(_tilt(n, b), n) - _axis_xy(_tilt(n, bump), n), np.full(len(n), r - rough)], "physical")
        _bake(bs, FT.WRINKLES[3 + k], lambda p, n, c=c: np.tile(np.asarray(c) - colour, (len(p), 1)), "physical")
    return bs


def _scene(bs, gains=None, env=(0.0, 0.0, 0.0)):
    v, t = uv_sphere((0, 0, 0), 0.7, rings=24, segments=48)
    sh = ShellMap.build(v, t, inner=0.05, outer=0.05, subdivide=1)
    if gains is not None:
        sh.crease(gains(v) if callable(gains) else np.tile(np.asarray(gains, float), (len(v), 1)))
    sh.on_sheet()
    sh.trims = True
    s = Scene(camera=Camera(position=(0, -4, 0), target=(0, 0, 0), fov_deg=21, width=48, height=48), environment=env, max_bounces=2)
    s.add_lamp("sun", power=3.0, rotation=(0.8, 0.5, 0.33, 0.0), angle=0.02)
    s.add_field("ball", bs, s.add_material(albedo=(0.5, 0.5, 0.5), bsdf=Principled(roughness=0.5)), shell=sh)
    return s


@pytest.fixture
def film(view_dev):
    from orrunrender.slang.film import FilmRenderer

    return lambda scene, spp=16: FilmRenderer(scene, "vulkan", device=view_dev).render(spp, seed=3)[..., :3]


SETS = ((RED, 0.25, 0.3), (BLUE, 0.8, -0.3))


def test_a_set_all_in_is_its_own_pictures(film):
    """With a set all the way in the ball looks as one baked with that set's own colour, roughness and bump; with none in,
    as one that has no wrinkles at all."""
    ball = _ball(sets=SETS)
    rest = film(_scene(_ball()))
    assert np.abs(film(_scene(ball, (0, 0, 0))) - rest).max() < 1e-5
    for g, (c, r, b) in zip(((1, 0, 0), (0, 1, 0)), SETS, strict=True):
        got, want = film(_scene(ball, g)), film(_scene(_ball(c, r, b)))
        assert np.abs(want - rest).mean() > 0.02  # (the sets do show)
        assert np.abs(got - want).mean() < 0.05 * np.abs(want - rest).mean()


def test_sets_come_in_where_their_vertices_say(film):
    """Half the ball creased: the other half stays as it was, and between them it changes smoothly."""
    ball = _ball(sets=SETS)
    rest, full = film(_scene(ball, (0, 0, 0))), film(_scene(ball, (1, 0, 0)))
    half = film(_scene(ball, lambda v: np.c_[np.clip(0.5 + 2.0 * v[:, 0], 0, 1), np.zeros((len(v), 2))]))
    assert np.abs(half[:, :12] - rest[:, :12]).max() < 2e-3
    assert np.abs(half[:, 36:] - full[:, 36:]).max() < 2e-3
    mid = np.abs(half[20:28, 23:25] - 0.5 * (rest + full)[20:28, 23:25]).mean()
    assert mid < 0.3 * np.abs(full - rest)[20:28, 23:25].mean()


def test_sets_that_say_the_same_do_not_pile_up(film):
    ball = _ball(sets=(SETS[0], SETS[0]))
    both = film(_scene(ball, (1, 1, 0)))
    np.testing.assert_allclose(both, film(_scene(ball, (1, 0, 0))), atol=2e-3)


def test_gains_follow_the_subdivided_sheet_and_stay_between_0_and_1():
    v, t = uv_sphere((0, 0, 0), 0.7, rings=8, segments=12)
    sh = ShellMap.build(v, t, inner=0.05, outer=0.05, subdivide=1)
    sh.crease(np.full((len(v), 3), 1.7))
    assert sh.wrinkle.shape == (len(sh.rest), 3) and sh.wrinkle.max() == 1.0
    with pytest.raises(ValueError, match="wrinkles for"):
        sh.crease(np.zeros((5, 3)))
