"""What a render shows of each thing and how far light goes (orrunrender.controls): each setting changes what it names, by
the amount simple scenes predict. tests/test_film_cycles.py compares a set of them with Cycles."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from orrunrender import controls as C
from orrunrender.scene import Camera, Lamp, LineStyle, Material, Mesh, Principled, Scene, Visibility

BLACK = (0.0, 0.0, 0.0)


def quad(name, pts, m, **k) -> Mesh:
    return Mesh(name, np.asarray(pts, float), np.array([[0, 1, 2], [0, 2, 3]]), m, **k)


def wall(name, y, m, half=1.0, x=0.0, z=0.0, **k) -> Mesh:
    return quad(name, [[x - half, y, z - half], [x + half, y, z - half], [x + half, y, z + half], [x - half, y, z + half]], m, **k)


def floor(m, half=6.0, z=0.0) -> Mesh:
    return quad("floor", [[-half, -half, z], [half, -half, z], [half, half, z], [-half, half, z]], m)


def film(scene, spp=16, **set_):
    from orrunrender.slang.film import FilmRenderer

    r = FilmRenderer(scene, **{k: v for k, v in set_.items() if k in ("spectral", "passes", "guides")})
    try:
        for k, v in set_.items():
            if k not in ("spectral", "passes", "guides"):
                setattr(r, k, v)
        img = np.asarray(r.render(spp), float)
        return img, r.alpha()
    finally:
        r.close()


def head_on(meshes, materials, env=(1.0, 1.0, 1.0), size=16, **k) -> Scene:
    return Scene(camera=Camera(position=(0, -4, 0), target=(0, 0, 0), width=size, height=size, fov_deg=20),
                 meshes=meshes, materials=materials, environment=env, **k)


def test_nothing_set_is_nothing():
    assert not C.Controls().limits_paths and C.Controls() == C.Controls()
    assert not C.used(C.table(Scene(materials=[Material()])))
    assert C.used(C.table(Scene(materials=[Material(seen=Visibility(glossy=False))])))
    assert Visibility(camera=False, shadow=False, holdout=True).row() == (1 | 32 | 64, -1, -1, -1)
    assert Visibility(lights=1 << 31).row()[1] == -(1 << 31)


def test_hidden_from_the_camera():
    red = Material(albedo=BLACK, emission=(1, 0, 0), seen=Visibility(camera=False))
    img, _ = film(head_on([wall("a", 0, 0), wall("b", 1, 1, 3)], [red, Material(albedo=BLACK, emission=(0, 1, 0))]))
    assert np.allclose(img, [0, 1, 0], atol=1e-6)


def test_passes_leave_out_what_the_camera_does_not_see():
    """Depth and normal are those of the first thing seen behind two hidden walls, as deep as that thing really is."""
    from orrunrender.slang.aov import render_layers

    hidden, shown = Material(albedo=(1, 0, 0), seen=Visibility(camera=False)), Material(albedo=(0, 1, 0))
    walls = [wall("a", 0, 0), wall("a2", 0.5, 0), wall("b", 1, 1, 3)]
    through = render_layers(head_on(walls, [hidden, shown]), 1, seed=3)
    alone = render_layers(head_on(walls[2:], [hidden, shown]), 1, seed=3)
    full = render_layers(head_on(walls, [dataclasses.replace(hidden, seen=Visibility()), shown]), 1, seed=3)
    for name in ("Depth", "Normal"):
        assert np.allclose(np.asarray(through[name]), np.asarray(alone[name]), atol=1e-4), name
    assert np.asarray(full["Depth"]).max() < np.asarray(through["Depth"]).min() - 0.9


@pytest.mark.parametrize("kind", ["diffuse", "glossy", "transmission"])
def test_hidden_from_one_kind_of_bounce(kind):
    """A bright wall behind the camera lights a surface of one kind; hiding it from that kind leaves only the sky's share,
    hiding it from another changes nothing."""
    surface = {"diffuse": Material(albedo=(0.5,) * 3, bsdf=Principled(specular_ior_level=0.0, roughness=1.0)),
               "glossy": Material(albedo=(1, 1, 1), bsdf=Principled(metallic=1.0, roughness=0.02)),
               "transmission": Material(albedo=(1, 1, 1), bsdf=Principled(transmission_weight=1.0, roughness=0.0, ior=1.0001))}[kind]
    y = 6 if kind == "transmission" else -9

    def light(**hide):
        m = Material(albedo=BLACK, emission=(5, 5, 5), seen=Visibility(camera=False, **hide))
        return film(head_on([wall("s", 0, 0, 2), wall("l", y, 1, 8)], [surface, m], env=BLACK, max_bounces=4), 64)[0].mean()

    full = light()
    assert full > 0.2 and light(**{kind: False}) < 0.03 * full
    other = "glossy" if kind == "diffuse" else "diffuse"
    assert light(**{other: False}) == pytest.approx(full, rel=0.03)


def _shadow_scene(seen=None, lamp=None, **k) -> Scene:
    s = Scene(camera=Camera(position=(0, 0, 6), target=(0, 0, 0), up=(0, 1, 0), width=32, height=32, fov_deg=40),
              materials=[Material(albedo=(0.5,) * 3), Material(albedo=(0.5,) * 3, seen=seen)], max_bounces=0,
              lamps=[lamp or Lamp(kind="sun", power=3.0, angle=0.01)], **k)
    s.meshes = [floor(0), quad("card", [[-0.5, -0.5, 1], [0.5, -0.5, 1], [0.5, 0.5, 1], [-0.5, 0.5, 1]], 1)]
    return s


def test_casts_no_shadow():
    s = _shadow_scene(Visibility(camera=False))
    dark = film(s)[0]
    assert dark[16, 16].max() < 1e-6 < dark[2, 2].min()
    lit = film(_shadow_scene(Visibility(camera=False, shadow=False)))[0]
    assert np.allclose(lit[16, 16], lit[2, 2], rtol=0.02)


def test_light_linking():
    sun = Lamp(kind="sun", power=3.0, angle=0.01, link=2)
    s = _shadow_scene(Visibility(camera=False), sun)
    s.materials[0] = dataclasses.replace(s.materials[0], seen=Visibility(lights=~(1 << 2)))
    assert film(s)[0].max() < 1e-6  # the floor is left out of this light
    s.materials[0] = dataclasses.replace(s.materials[0], seen=Visibility(lights=1 << 2))
    assert film(s)[0][2, 2].min() > 0.3
    s.materials[1] = dataclasses.replace(s.materials[1], seen=Visibility(camera=False, shadows=~(1 << 2)))
    img = film(s)[0]
    assert np.allclose(img[16, 16], img[2, 2], rtol=0.02)  # the card lets this light by
    lamp = Lamp(kind="point", power=200.0, position=(0, 0, 3), link=0)
    s = _shadow_scene(Visibility(camera=False, shadow=False), lamp)
    base = film(s, 64)[0].mean()
    s.materials[0] = dataclasses.replace(s.materials[0], seen=Visibility(lights=1 << 1))
    assert base > 0.1 and film(s, 64)[0].max() < 1e-6


def test_transparent_film_and_holdout():
    red = Material(albedo=BLACK, emission=(1, 0, 0))
    s = head_on([wall("a", 0, 0, 0.35)], [red], controls=C.Controls(transparent=True))
    img, a = film(s, 64)
    assert a[8, 8] == 1 and a[0, 0] == 0 and img[0, 0].max() == 0 and np.allclose(img[8, 8], [1, 0, 0])
    assert np.allclose(img[..., 0], a, atol=1e-6)  # premultiplied, also along the edge
    s.materials[0] = dataclasses.replace(red, seen=Visibility(holdout=True))
    img, a = film(s)
    assert a.max() == 0 and img.max() == 0
    s.controls = None  # with the sky in the picture the holdout is a black hole in it
    img, a = film(s)
    assert a[8, 8] == 0 and img[8, 8].max() == 0 and a[0, 0] == 1 and img[0, 0].min() == 1


def test_transparent_glass():
    glass = Material(albedo=(1, 1, 1), bsdf=Principled(transmission_weight=1.0, roughness=0.0, ior=1.3))
    s = head_on([wall("a", 0, 0), wall("b", 0.2, 0)], [glass], max_bounces=6, controls=C.Controls(transparent=True))
    assert film(s, 64)[1][8, 8] > 0.99
    s.controls = C.Controls(transparent=True, transparent_glass=True)
    assert film(s, 256)[1].mean() < 0.15
    s.materials[0] = dataclasses.replace(glass, bsdf=dataclasses.replace(glass.bsdf, roughness=0.3))
    assert film(s, 64)[1][8, 8] > 0.99  # rougher than the limit


def test_shadow_catcher():
    s = _shadow_scene(Visibility(camera=False), environment=(0.2, 0.3, 0.4))
    s.materials[0] = dataclasses.replace(s.materials[0], seen=Visibility(catcher=True))
    s.controls = C.Controls(transparent=True)
    img, a = film(s, 64)
    assert img.max() < 1e-6 and a[2, 2] < 0.05
    # under the card the sun is gone and part of the sky with it
    full = Scene(**{**{f.name: getattr(s, f.name) for f in dataclasses.fields(s)}, "controls": None})
    full.materials = [Material(albedo=(0.5,) * 3), s.materials[1]]
    lit = film(full, 256)[0]
    bare = film(dataclasses.replace(full, meshes=full.meshes[:1]), 256)[0]
    assert a[14:18, 14:18].mean() == pytest.approx(1 - (lit / bare)[14:18, 14:18].mean(), abs=0.03)
    s.controls = None  # over the sky's own colour
    img, _ = film(s, 64)
    assert np.allclose(img[2, 2], (0.2, 0.3, 0.4), rtol=0.05)
    assert np.allclose(img[14:18, 14:18].mean((0, 1)), (lit / bare)[14:18, 14:18].mean((0, 1)) * (0.2, 0.3, 0.4), atol=0.01)


def test_a_shadow_catcher_counts_once_in_the_denoisers_guides():
    """Its second look at the scene (the catchers alone) isn't part of what the denoiser is told."""
    from orrunrender.slang.film import FilmRenderer

    s = _shadow_scene(Visibility(camera=False), environment=(0.2, 0.3, 0.4))
    s.materials[0] = dataclasses.replace(s.materials[0], albedo=(0.4,) * 3, seen=Visibility(catcher=True))
    with FilmRenderer(s, guides=True) as r:
        r.render(16)
        alb, nrm = r.guides()
    assert np.allclose(alb[14:18, 14:18], 0.4, atol=0.02)
    assert np.allclose(np.linalg.norm(nrm[14:18, 14:18], axis=-1), 1.0, atol=0.02)


def _box_of_light(controls=None, bounces=8) -> Scene:
    """Inside a closed dull room every bounce adds light."""
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    t = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4],
                  [1, 5, 7], [1, 7, 3]])
    return Scene(camera=Camera(position=(0, -0.9, 0), target=(0, 1, 0), width=12, height=12, fov_deg=60),
                 meshes=[Mesh("room", v, t, 0)], materials=[Material(albedo=(0.5,) * 3, emission=(1, 1, 1))],
                 max_bounces=bounces, controls=controls)


def test_bounces_by_kind_and_minimum():
    # emission 1, albedo 1/2: after n bounces of light 1 + 1/2 + ... + 1/2^(n + 1)
    for n in (0, 1, 3):
        img, _ = film(_box_of_light(C.Controls(diffuse=n)), 128)
        total, _ = film(_box_of_light(None, n), 128)
        assert img.mean() == pytest.approx(2 - 0.5 ** (n + 1), rel=0.02) and total.mean() == pytest.approx(img.mean(), rel=0.02)
    assert film(_box_of_light(C.Controls(glossy=0)), 64)[0].mean() == pytest.approx(film(_box_of_light(), 64)[0].mean(), rel=0.02)
    assert film(_box_of_light(C.Controls(min_bounces=8)), 64)[0].mean() == pytest.approx(2 - 0.5**9, rel=0.02)


def test_glass_and_see_through_limits():
    clear = Material(albedo=(1, 1, 1), opacity=0.0, bsdf=Principled())
    stack = [wall(f"w{i}", 0.2 * i, 0) for i in range(4)]
    s = head_on(stack, [clear])
    assert film(s)[0].min() == 1
    s.controls = C.Controls(transparency=4)
    assert film(s)[0].min() == 1
    s.controls = C.Controls(transparency=3)
    assert film(s)[0].max() == 0
    glass = Material(albedo=(1, 1, 1), bsdf=Principled(transmission_weight=1.0, roughness=0.0, ior=1.0001))
    s = head_on(stack, [glass], max_bounces=12)
    assert film(s)[0].mean() == pytest.approx(1, abs=0.02)
    s.controls = C.Controls(transmission=3)
    assert film(s)[0].mean() == pytest.approx(1, abs=0.02)  # the fourth goes through and ends on what it meets: the sky
    s.controls = C.Controls(transmission=2)
    assert film(s)[0].mean() < 0.02


def _caustic(**k) -> Scene:
    """A dull floor lit only over a mirror."""
    s = Scene(camera=Camera(position=(0, 0, 0.9), target=(0, 0, 0), up=(0, 1, 0), width=8, height=8, fov_deg=60),
              materials=[Material(albedo=(0.8,) * 3), Material(albedo=(1, 1, 1), bsdf=Principled(metallic=1.0, roughness=0.05))],
              max_bounces=4, **k)
    s.meshes = [floor(0, 1.0), quad("mirror", [[-9, -9, 2], [-9, 9, 2], [9, 9, 2], [9, -9, 2]], 1)]
    s.environment = (1, 1, 1)
    return s


def test_caustics_and_glossy_blur():
    on = film(_caustic(), 256)[0].mean()
    assert film(_caustic(controls=C.Controls(reflective_caustics=False)), 256)[0].mean() < 0.35 * on
    assert film(_caustic(controls=C.Controls(refractive_caustics=False)), 256)[0].mean() == pytest.approx(on, rel=0.05)
    img, _ = film(_caustic(controls=C.Controls(filter_glossy=1.0)), 256)
    assert img.mean() == pytest.approx(on, rel=0.25)


def test_light_threshold_keeps_the_mean():
    lamps = [Lamp(kind="point", power=30.0, position=(x, 0, 2.5), radius=0.05) for x in (-2, 0, 2)]
    s = Scene(camera=Camera(position=(0, 0, 6), target=(0, 0, 0), up=(0, 1, 0), width=16, height=16, fov_deg=40),
              materials=[Material(albedo=(0.5,) * 3)], meshes=[floor(0)], lamps=lamps, max_bounces=0)
    base = film(s, 256)[0].mean()
    s.controls = C.Controls(light_threshold=0.5)
    assert film(s, 256)[0].mean() == pytest.approx(base, rel=0.03)


def test_short_look_for_the_sky():
    s = _box_of_light(C.Controls(ao_bounces=1, ao_distance=0.01, ao_factor=1.0))
    s.materials = [Material(albedo=(0.5,) * 3)]
    s.environment = (1, 1, 1)
    near = film(s, 64)[0].mean()  # nothing that near: the sky counts as seen from the second bounce on
    s.controls = C.Controls(ao_bounces=1, ao_distance=100.0)
    assert near > 0.2 and film(s, 64)[0].max() < 1e-6
    s.controls = C.Controls(ao_bounces=1, ao_distance=0.01, ao_factor=0.5)
    assert film(s, 64)[0].mean() == pytest.approx(0.5 * near, rel=0.05)


def _ink(line, size=64, **k):
    white = dict(albedo=BLACK, emission=(1, 1, 1))
    s = head_on([wall("a", 0, 0, 0.4)], [Material(**white, line=line)], env=(0.5, 0.5, 0.5), size=size, **k)
    return film(s, 64)[0][..., 0]


def test_lines_round_a_thing():
    img = _ink(LineStyle(width=4.0))
    row = img[32]
    dark = 1 - np.minimum(row / np.where(row > 0.5, row, 0.5), 1)
    dark = np.clip((0.5 - row) / 0.5, 0, 1)  # black against both the white square and the grey sky
    left, right = dark[:32].sum(), dark[32:].sum()
    assert left == pytest.approx(4.0, abs=0.7) and right == pytest.approx(4.0, abs=0.7)
    assert np.allclose(img[24:40, 24:40], 1, atol=1e-6) and np.allclose(img[:4], 0.5, atol=1e-6)
    assert _ink(LineStyle(width=4.0, outline=False)).min() > 0.49


def test_lines_inside_a_thing():
    white = dict(albedo=BLACK, emission=(1, 1, 1))

    def ink(line, bend=1.0, step=0.0):
        a = Mesh("bent", np.array([[-9, bend * 9, -9], [0, 0, -9], [0, 0, 9], [-9, bend * 9, 9], [9, bend * 9, -9], [9, bend * 9, 9.0],
                                   [0, step, -9], [0, step, 9]]),
                 np.array([[0, 1, 2], [0, 2, 3], [6, 4, 5], [6, 5, 7]]), 0)
        return (film(head_on([a], [Material(**white, line=line)], size=32), 32)[0][16, :, 0] < 0.5).sum()

    assert ink(LineStyle(width=3, crease=40)) >= 2 and ink(LineStyle(width=3, crease=100)) == 0
    assert ink(LineStyle(width=3, crease=40), bend=0.1) == 0
    assert ink(LineStyle(width=3, crease=180, fold=0.3), bend=0.0, step=1.0) >= 2
    assert ink(LineStyle(width=3, crease=180, fold=0.0), bend=0.0, step=1.0) == 0


def test_things_drawn_as_one_have_no_line_between():
    white = dict(albedo=BLACK, emission=(1, 1, 1))

    def ink(group):
        mats = [Material(**white, line=LineStyle(width=4, crease=180, group=g)) for g in group]
        s = head_on([wall("a", 0, 0, 2, x=-2), wall("b", 0, 1, 2, x=2)], mats, size=32)
        return (film(s, 32)[0][16, :, 0] < 0.5).sum()

    assert ink((-1, -1)) >= 2 and ink((3, 3)) == 0


def test_spectral_takes_the_settings():
    red = Material(albedo=BLACK, emission=(1, 1, 1))
    s = head_on([wall("a", 0, 0, 0.35)], [red], controls=C.Controls(transparent=True))
    img, a = film(s, 64, spectral=True)
    assert a[8, 8] == 1 and a[0, 0] == 0 and img[8, 8].mean() == pytest.approx(1, abs=0.05)


def test_scene_file_keeps_the_settings(tmp_path):
    from orrunrender.lens import CameraFilm

    f = CameraFilm(kind="fisheye", shift=(0.1, 0.2), shutter_curve=((0.0, 1.0), (1.0, 0.5)), bokeh=np.eye(3), region=(1, 2, 30, 40))
    s = Scene(camera=Camera(film=f), controls=C.Controls(transparent=True, diffuse=3), lamps=[Lamp(link=3, seen=Visibility(glossy=False))],
              materials=[Material(seen=Visibility(catcher=True), line=LineStyle(width=3.0, colour=(1, 0, 0)), link=4)])
    s.save(tmp_path / "a")
    b = Scene.load(tmp_path / "a")
    assert b.controls == s.controls and b.materials[0] == s.materials[0] and b.lamps == s.lamps
    assert np.array_equal(b.camera.film.bokeh, np.eye(3)) and dataclasses.replace(b.camera.film, bokeh=None) == dataclasses.replace(f, bokeh=None)


def test_a_camera_can_move_without_a_new_renderer():
    from orrunrender.lens import CameraFilm
    from orrunrender.slang.film import FilmRenderer

    red = Material(albedo=BLACK, emission=(1, 0, 0))
    s = head_on([wall("a", 0, 0, 0.3)], [red], env=BLACK)
    s.camera.film = CameraFilm(shift=(0.4, 0.0))
    r = FilmRenderer(s)
    try:
        one = np.asarray(r.render(8))
        assert r.move_camera(dataclasses.replace(s.camera, film=CameraFilm(shift=(-0.4, 0.0))))
        two = np.asarray(r.render(8))
        assert np.abs(one[:, ::-1] - two).mean() < 0.02 < np.abs(one - two).mean()
        assert not r.move_camera(dataclasses.replace(s.camera, film=None))
    finally:
        r.close()


def test_names_with_a_lamp_that_is_a_shape():
    """An area lamp becomes a mesh of the renderer's own: the fields after it still get their own names in Cryptomatte."""
    from orrunrender.field import from_sdf
    from orrunrender.scene import FieldInstance, Lamp
    from orrunrender.slang.aov import render_layers

    ball = from_sdf(lambda p: np.linalg.norm(p, axis=1) - 0.5, (-0.7,) * 3, (0.7,) * 3, 0.1)
    sc = head_on([wall("wall", 1, 0, 3)], [Material(), Material(albedo=(0, 1, 0))])
    sc.fields = [FieldInstance("ball", ball, np.eye(4)[:3], 1)]
    sc.lamps = [Lamp(kind="area", position=(0, -8, 3), power=50.0)]
    lay = render_layers(sc, 1, seed=3)
    ranks, names = lay.crypto["CryptoObject"]
    assert set(names) == {"wall", "ball"}
    got = np.asarray(ranks).reshape(16, 16, -1, 2)[:, :, 0, 0]
    hashes = {k: np.array([int(v, 16)], np.uint32).view(np.float32)[0] for k, v in names.items()}
    assert got[8, 8] == hashes["ball"] and got[0, 0] == hashes["wall"]
