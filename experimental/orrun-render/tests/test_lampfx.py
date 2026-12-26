"""What is on a lamp or in its way (orrunrender.lampfx) and light portals: each against the same thing built of real geometry,
or a sum worked out by hand."""
from __future__ import annotations

import math

import numpy as np
import pytest

from orrunrender import lampfx as X
from orrunrender.scene import Camera, EnvMap, Lamp, Material, Mesh, Scene, Sky, quat_shining

BLACK = (0.0, 0.0, 0.0)


def quad(name, pts, m=0) -> Mesh:
    return Mesh(name, np.asarray(pts, float), np.array([[0, 1, 2], [0, 2, 3]]), m)


def table_top(half=2.0, z=0.0):
    return quad("floor", [[-half, -half, z], [half, -half, z], [half, half, z], [-half, half, z]])


def from_above(lamps, meshes=(), size=48, **k) -> Scene:
    """A grey floor seen straight down from 6 m: 2 x 2 m of it fill the picture."""
    fov = math.degrees(2 * math.atan(1.0 / 6.0))
    cam = Camera(position=(0, 0, 6), target=(0, 0, 0), up=(0, 1, 0), width=size, height=size, fov_deg=fov)
    return Scene(camera=cam, materials=[Material(albedo=(0.5,) * 3), Material(albedo=BLACK)],
                 meshes=[table_top(), *meshes], lamps=lamps, max_bounces=1, **k)


def film(scene, spp=64, seed=0, **set_):
    from orrunrender.slang.film import FilmRenderer

    r = FilmRenderer(scene, **{k: v for k, v in set_.items() if k in ("spectral",)})
    try:
        for k, v in set_.items():
            if k != "spectral":
                setattr(r, k, v)
        return np.asarray(r.render(spp, seed=seed), float)
    finally:
        r.close()


def down(**k) -> Lamp:
    return Lamp(**{"kind": "area", "power": 60.0, "position": (0.0, 0.0, 2.0), "size": (0.3, 0.3), "name": "key", **k})


# -- without a graphics program ----------------------------------------------------------------------------------------


def test_nothing_set_is_nothing():
    assert X.LampFx().plain and X.LampFx(pattern=X.Pattern("dots", strength=0.0)).plain
    assert not X.LampFx(gel=(1, 0.5, 0)).plain and not X.LampFx(flaps=((30, 0.2), (90, 0), (90, 0), (90, 0))).plain
    rows, fx, portals, shares = X.table(Scene(lamps=[down()]), {1: down()}, 2)
    assert not fx and not portals and not shares and len(rows) == 1


def test_wrong_settings_are_refused():
    for make in (lambda: X.Pattern("no such pattern"), lambda: X.Pattern("dots", distance=-1), lambda: X.LampFx(flaps=((0, 1),)),
                 lambda: X.LampFx(gel=(-1, 0, 0)), lambda: X.Blocker("cone"), lambda: X.Blocker(size=(1, 0, 1))):
        with pytest.raises(ValueError):
            make()


@pytest.mark.parametrize("name", X.PATTERNS)
def test_patterns_hold_back_some_light(name):
    img = X.picture(name)
    assert img.shape == (512, 512, 3) and img.min() >= 0.0 and img.max() <= 1.0
    assert 0.15 < img.mean() < 0.9 and img.std() > 0.1


@pytest.mark.parametrize("name", ["leaves", "branches", "breakup", "clouds", "water", "dots", "grid"])
def test_patterns_repeat_without_a_seam(name):
    img = X.picture(name)[..., 0]
    inside = np.abs(np.diff(img, axis=1)).mean()
    assert np.abs(img[:, 0] - img[:, -1]).mean() < 2.0 * inside + 1e-3


IES = """IESNA:LM-63-2002
[TEST] made for this test
TILT=NONE
1 1000 1.0 {nv} {nh} 1 1 0 0 0
1.0 1.0 100
{vert}
{hor}
{cd}
"""


def ies(vert, hor, cd) -> str:
    def line(v):
        return " ".join(str(x) for x in v)
    return IES.format(nv=len(vert), nh=len(hor), vert=line(vert), hor=line(hor), cd="\n".join(line(c) for c in cd))


def test_ies_reads_symmetry_and_keeps_the_power():
    tab = X.read_ies(ies([0, 90, 180], [0], [[100, 100, 100]]))
    assert np.allclose(tab, 1.0)
    half = X.read_ies(ies([0, 90, 180], [0, 90, 180], [[2, 2, 2], [1, 1, 1], [0, 0, 0]]))
    assert np.allclose(half[60, 0] / half[60, 18], 2.0) and np.allclose(half[60, 18], half[60, 54]) and half[60, 36] == 0
    down_only = X.read_ies(ies([0, 45, 90], [0], [[1000, 500, 0]]))
    assert down_only[0, 0] > down_only[40, 0] > 0 and down_only[100, 0] == 0
    for bad in ("TILT=NONE\n1 2 3", "TILT=NONE\n1 1000 1 5 5 2 1 0 0 0 1 1 1", ies([0, 90], [0], [[0, 0]])):
        with pytest.raises(ValueError):
            X.read_ies(bad)


def test_saved_scenes_keep_it(tmp_path):
    img = np.random.default_rng(0).random((4, 8, 3))
    s = from_above([down(fx=X.LampFx(gel=(1, 0.5, 0.25), pattern=X.Pattern(img, 0.4, (1, 2)), flaps=((20, 0.3),) * 4))],
                   blockers=[X.Blocker("disk", (0, 0, 1), density=0.5, lamps=("key",))],
                   light_portals=[X.LightPortal((1, 2, 3), size=(1, 2))])
    s.save(tmp_path / "s")
    t = Scene.load(tmp_path / "s")
    a, b = (X.table(x, {-1: x.lamps[0]}, 1)[0] for x in (s, t))
    assert np.array_equal(a, b)
    assert t.light_portals[0].size == (1, 2) and t.blockers[0].lamps == ("key",)


# -- pictures ----------------------------------------------------------------------------------------------------------


def test_flaps_blockers_and_gel_match_black_cards():
    """Flaps and blockers against black cards of the same shape, in one picture each."""
    h, L, a = 0.15, 0.25, math.radians(20)
    fx = X.LampFx(gel=(1.0, 0.5, 0.25), flaps=((20, L), (90, 0), (90, 0), (90, 0)))
    block = X.Blocker("rectangle", (0.25, 0.1, 1.0), size=(0.3, 0.5, 1))
    got = film(from_above([down(fx=fx)], blockers=[block]), 256)
    x1, z1 = -h - L * math.sin(a), 2.0 - L * math.cos(a)
    flap = quad("flap", [[-h, -h, 2], [-h, h, 2], [x1, h + L / 2, z1], [x1, -h - L / 2, z1]], 1)
    card = quad("card", [[0.1, -0.15, 1], [0.4, -0.15, 1], [0.4, 0.35, 1], [0.1, 0.35, 1]], 1)
    want = film(from_above([down()], [flap, card]), 256)
    seen = np.ones(got.shape[:2], bool)  # the camera sees the real card itself: leave its pixels out
    y, x = np.mgrid[0:48, 0:48]
    wx, wy = (x + 0.5) / 24 - 1, 1 - (y + 0.5) / 24
    k = 6.0 / 5.0
    seen &= ~((wx > 0.1 * k - 0.05) & (wx < 0.4 * k + 0.05) & (wy > -0.15 * k - 0.05) & (wy < 0.35 * k + 0.05))
    k = 6.0 / (6.0 - 2.0)
    seen &= ~((wx < -h + 0.05) & (wx > x1 * k - 0.1) & (np.abs(wy) < (h + L / 2) * k + 0.05))
    g, w = got[seen], want[seen] * np.array([1.0, 0.5, 0.25])
    assert abs(g.mean() / w.mean() - 1) < 0.02
    assert np.abs(g - w).mean() < 0.05 * w.mean()
    assert got[..., 0].min() < 0.35 * got[..., 0].max()  # there is a shadow at all


def test_a_pattern_falls_where_it_should():
    """The sun straight down through a half-black slide: light on the right, dark on the left; a frame outside it."""
    img = np.zeros((2, 2, 3))
    img[0, 1] = (1, 0, 0)  # top right red
    img[1, 1] = (0, 1, 0)
    sun = Lamp("sun", power=3.0, position=(0, 0, 3), angle=math.radians(0.1), name="sun",
               fx=X.LampFx(pattern=X.Pattern(np.kron(img, np.ones((32, 32, 1))), 1.0, (1.0, 1.0))))
    got = film(from_above([sun]), 32)
    want = 0.5 * 3.0 / math.pi
    assert np.allclose(got[16:20, 28:32].mean((0, 1)), (want, 0, 0), atol=0.02 * want)  # up is up, right is right
    assert np.allclose(got[28:32, 28:32].mean((0, 1)), (0, want, 0), atol=0.02 * want)
    assert got[16:32, 14:22].max() < 1e-6 and got[2:8].max() < 1e-6


def test_a_pattern_on_a_spot_itself_still_works():
    """At distance 0 the slide lies just outside the ball that shines: half the light goes, not none of it."""
    half = np.zeros((8, 8, 3))
    half[:, 4:] = 1.0
    spot = {"kind": "spot", "power": 200.0, "position": (0, 0, 2), "spot_size": 1.2, "radius": 0.2, "name": "key"}
    want = film(from_above([Lamp(**spot)]), 32).mean()
    got = film(from_above([Lamp(**spot, fx=X.LampFx(pattern=X.Pattern(half, 0.0)))]), 32)
    assert 0.3 * want < got.mean() < 0.7 * want and got[:, 30:].mean() > 1.5 * got[:, :18].mean()


def test_a_light_profile_turns_as_in_cycles():
    """0 degrees round is the lamp's -y, 90 its +x (measured against Cycles 5.3: the same picture within 0.5 %)."""
    def lit(k):
        rows = [[1, 1, 1] if j % 4 == k else [0, 0, 0] for j in range(5)]
        a = film(from_above([Lamp("point", power=100.0, position=(0, 0, 3), radius=0.01, name="key",
                                  fx=X.LampFx(ies=ies([0, 45, 90], [0, 90, 180, 270, 360], rows)))]), 16).mean(-1)
        return {"up": a[:16].mean(), "down": a[-16:].mean(), "left": a[:, :16].mean(), "right": a[:, -16:].mean()}
    for k, side in enumerate(("down", "right", "up", "left")):
        a = lit(k)
        assert max(a, key=a.get) == side, (k, a)


def test_lamp_factors_and_blocked_groups():
    """Diffuse at a half halves a dull floor; a blocker works on the lamp it names alone."""
    plain = film(from_above([down()]), 64)
    half = film(from_above([down(fx=X.LampFx(factors=(0.5, 1.0, 1.0)))]), 64)
    assert abs(half.mean() / plain.mean() - 0.5) < 0.01
    all_over = X.Blocker("sphere", (0, 0, 1), size=(9, 9, 1.9), density=0.75, lamps=("key",))
    two = film(from_above([down(), down(name="fill")], blockers=[all_over]), 64)
    assert abs(two.mean() / plain.mean() - 1.25) < 0.02


def room(portal: bool, sky=None) -> Scene:
    """A closed 4 x 4 x 3 m room with one window, 1 x 1 m, in the wall x = 2; the sky is the only light."""
    a, b, h = 2.0, 2.0, 3.0
    y0, y1, z0, z1 = -0.5, 0.5, 1.0, 2.0

    def wall(p, q, r, s):
        return quad("w", [p, q, r, s])
    m = [wall((-a, -b, 0), (a, -b, 0), (a, b, 0), (-a, b, 0)), wall((-a, -b, h), (-a, b, h), (a, b, h), (a, -b, h)),
         wall((-a, -b, 0), (-a, b, 0), (-a, b, h), (-a, -b, h)), wall((-a, -b, 0), (-a, -b, h), (a, -b, h), (a, -b, 0)),
         wall((-a, b, 0), (a, b, 0), (a, b, h), (-a, b, h)),
         wall((a, -b, 0), (a, y0, 0), (a, y0, h), (a, -b, h)), wall((a, y1, 0), (a, b, 0), (a, b, h), (a, y1, h)),
         wall((a, y0, 0), (a, y1, 0), (a, y1, z0), (a, y0, z0)), wall((a, y0, z1), (a, y1, z1), (a, y1, h), (a, y0, h))]
    s = Scene(camera=Camera(position=(1.5, -1.5, 1.6), target=(-2, 1, 1.0), width=32, height=24, fov_deg=65),
              materials=[Material(albedo=(0.7,) * 3)], meshes=m, max_bounces=4)
    if isinstance(sky, EnvMap):
        s.set_env_map(sky)
    elif sky is not None:
        s.sky = sky
    if portal:
        s.light_portals = [X.LightPortal((a, 0, 1.5), quat_shining((-1, 0, 0)), (1.0, 1.0))]
    return s


def test_a_portal_keeps_the_light_and_loses_the_grain():
    sky = Sky((0.4, 0.6, 1.0), (1.0, 1.0, 1.0), (0.2, 0.2, 0.2))
    off = np.stack([film(room(False, sky), 64, seed=k) for k in range(4)])
    on = np.stack([film(room(True, sky), 64, seed=k) for k in range(4)])
    assert abs(on.mean() / off.mean() - 1) < 0.02
    grain = [float(np.sqrt(x.var(0, ddof=1).mean())) for x in (off, on)]
    print("grain without and with", grain)
    assert grain[1] < grain[0] / 3


# -- Cast Shadow and the camera (controls.Visibility) ------------------------------------------------------------------


def test_a_lamp_without_shadows_shines_through_everything():
    from orrunrender.controls import Visibility

    lid = quad("lid", [[-0.4, -0.4, 1.0], [0.4, -0.4, 1.0], [0.4, 0.4, 1.0], [-0.4, 0.4, 1.0]], 1)
    open_ = film(from_above([down()]), 256)[24, 24]

    def under(lamp, spp):
        sc = from_above([lamp], [lid])
        sc.materials[1].seen = Visibility(camera=False)  # the camera looks through the lid, light does not
        return film(sc, spp)[24, 24]

    shaded, through = under(down(), 64), under(down(seen=Visibility(cast_shadow=False)), 256)
    assert shaded.max() < 0.02 * open_.max()
    assert through == pytest.approx(open_, rel=0.03)


def test_the_camera_sees_a_lamp_that_is_shown():
    from orrunrender.controls import Visibility

    cam = Camera(position=(0, 0, -2), target=(0, 0, 0), up=(0, 1, 0), width=32, height=32, fov_deg=40.0)

    def seen(**k):
        lamps = [Lamp("area", power=10.0, position=(0, 0, 1.0), size=(0.5, 0.5), name="back", **k),
                 Lamp("area", power=50.0, position=(0, 0, 0.0), size=(0.5, 0.5), name="hidden")]
        return film(Scene(camera=cam, materials=[Material()], meshes=[], lamps=lamps, environment=BLACK), 16)

    assert seen()[16, 16].max() == 0.0
    img = seen(seen=Visibility(shown=True))
    assert img[16, 16] == pytest.approx([10.0 / (math.pi * 0.25)] * 3, rel=0.01)  # past the hidden one in front of it
    assert img[1, 1].max() == 0.0


def test_fog_and_the_sun_go_through_what_a_lamp_has_on_it():
    """In fog alone, light through a half-black slide or past a blocker is on one side only; a sun's gel colours it."""
    from orrunrender.fog import fog_volume

    half = np.zeros((8, 8, 3))
    half[:, 4:] = 1.0

    def fog(lamp, **k):
        s = Scene(camera=Camera(position=(0, 0, 6), target=(0, 0, 0), up=(0, 1, 0), width=48, height=48, fov_deg=20), lamps=[lamp], max_bounces=0, **k)  # (no light from fog to fog)
        s.add_volume(fog_volume((-2, -2, 0), (2, 2, 2.4), 20.0))
        return film(s, 128)

    spot = {"kind": "spot", "power": 400.0, "position": (0, 0, 2), "spot_size": 0.7, "radius": 0.02, "name": "key"}
    plain = fog(Lamp(**spot))
    slide = fog(Lamp(**spot, fx=X.LampFx(pattern=X.Pattern(half, 0.3), gel=(1.0, 0.5, 0.0))))
    held = fog(Lamp(**spot), blockers=[X.Blocker("box", (-1.0, 0, 1.8), size=(2.0, 4.0, 0.1))])
    for a in (slide, held):
        assert a[:, 31:, 0].mean() == pytest.approx(plain[:, 31:, 0].mean(), rel=0.05)  # (past the soft edge, 4 pixels wide)
        assert a[:, :21, 0].mean() < 0.35 * plain[:, :21, 0].mean()
    assert slide[..., 1].sum() == pytest.approx(0.5 * slide[..., 0].sum(), rel=0.02) and slide[..., 2].max() < 1e-6
    sun = {"kind": "sun", "power": 3.0, "position": (0, 0, 3), "angle": 0.01, "name": "sun"}
    a, b = film(from_above([Lamp(**sun)]), 16), film(from_above([Lamp(**sun, fx=X.LampFx(gel=(1.0, 0.5, 0.0), ies=ies([0, 90], [0], [[9, 1]])))]), 16)
    assert np.allclose(b.mean((0, 1)), a.mean((0, 1)) * (1.0, 0.5, 0.0), rtol=0.01)
