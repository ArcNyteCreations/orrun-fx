# SPDX-License-Identifier: GPL-3.0-or-later
"""orrunrender.fog: the lighting presets' fog as an FR6 volume (docs/plans/lighting.md "Atmosphere"). CPU only."""

import math

import numpy as np
import pytest

from orrunrender import fog as F
from orrunrender.look import apply_look
from orrunrender.scene import Scene

LO, HI = (-2.0, -2.0, -0.1), (2.0, 2.0, 3.0)


def test_visibility_is_where_two_percent_gets_through():
    """Koschmieder: an object at the visibility distance keeps 2% of its contrast (exp(-3.912))."""
    t = F.transmittance((-100, -1, -1), (100, 1, 1), 30.0, (-15.0, 0.0, 0.0), (15.0, 0.0, 0.0))
    assert t == pytest.approx(math.exp(-3.912), rel=1e-6)
    assert F.sigma_of_visibility(10.0) == pytest.approx(0.3912)


def test_height_fog_halves_every_height_and_is_full_below_the_base():
    p = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.0, 0.0, 1.0]])
    d = F.fog_density(p, 1.0, height=0.5, base=0.0)
    assert d == pytest.approx([1.0, 1.0, 0.5, 0.25])


def test_patchy_fog_is_repeatable_and_has_gaps():
    p = np.random.default_rng(0).uniform(-5, 5, (4000, 3))
    a = F.fog_density(p, 1.0, noise=0.8, noise_scale=1.0, seed=3)
    assert a == pytest.approx(F.fog_density(p, 1.0, noise=0.8, noise_scale=1.0, seed=3))
    assert not np.allclose(a, F.fog_density(p, 1.0, noise=0.8, noise_scale=1.0, seed=4))
    assert a.min() < 0.4 < 1.0 < a.max()  # clear gaps and thick patches
    assert 0.0 < F.value_noise(p).min() and F.value_noise(p).max() < 1.0


def test_fog_volume_fills_its_box_and_records_its_settings():
    v = F.fog_volume(LO, HI, 20.0, color=(0.8, 0.85, 0.9), anisotropy=0.6, voxels=32)
    g = v.density
    vs = g.voxel_size
    assert vs == pytest.approx(4.0 / 32)
    assert g.blocks.max() == pytest.approx(F.sigma_of_visibility(20.0), rel=1e-6)
    filled = (g.blocks > 0).sum()
    assert filled == 32 * 32 * math.ceil(3.1 / vs)  # every voxel of the box, none of the tile padding
    assert v.anisotropy == pytest.approx(0.6) and v.color == pytest.approx((0.8, 0.85, 0.9))
    assert v.meta["fog"]["lo"] == list(LO) and v.meta["fog"]["sigma"] == pytest.approx(0.1956)
    with pytest.raises(ValueError):
        F.fog_volume((0, 0, 0), (1, 1, 0), 20.0)


def test_apply_look_adds_fog_beside_smoke():
    look = {"world": {"kind": "const", "color": (0.1, 0.1, 0.1)}, "lights": [], "materials": {},
            "atmosphere": {"visibility": 15.0, "lo": list(LO), "hi": list(HI), "anisotropy": 0.4}}
    sc = Scene()
    _, notes = apply_look(sc, look)
    assert len(sc.volumes) == 1 and sc.volumes[0].name == "fog" and not any("fog" in n for n in notes)
    sc2 = Scene()
    sc2.add_volume(F.fog_volume((0, 0, 0), (1, 1, 1), 5.0, voxels=8))
    _, notes = apply_look(sc2, look)
    assert len(sc2.volumes) == 2 and not any("fog" in n for n in notes)
    _, notes = apply_look(Scene(), {**look, "atmosphere": {"visibility": 15.0}})
    assert any("needs a box" in n for n in notes)


# -- on the GPU (lavapipe in CI) --------------------------------------------------------------------------------------
def _vulkan_ok() -> bool:
    spy = pytest.importorskip("slangpy")
    try:
        spy.Device(type=spy.DeviceType.vulkan).close()
        return True
    except Exception:  # noqa: BLE001
        return False


def test_a_spot_in_fog_draws_a_beam():
    """Acceptance 6: a spot shining down through fog in front of a dark backdrop shows its cone: the pixels inside
    the beam are over 3x brighter than the fog beside it (single scattering of the spot only)."""
    if not _vulkan_ok():
        pytest.skip("no Vulkan device (install mesa-vulkan-drivers)")
    from orrunrender.look import quat_shining
    from orrunrender.scene import Camera, Lamp
    from orrunrender.slang import FilmRenderer

    w = 32
    sc = Scene(camera=Camera(position=(0, -8, 1.5), target=(0, 0, 1.5), fov_deg=50, width=w, height=w), max_bounces=1)
    sc.add_material(albedo=(0.0, 0.0, 0.0))
    sc.add_mesh("far", [[50, 50, -50], [51, 50, -50], [50, 51, -50]], [[0, 1, 2]], 0)
    la = Lamp(kind="spot", power=1000.0, position=(0, 0, 3), radius=0.02, spot_size=math.radians(20), spot_blend=0.0,
              name="beam")
    la.rotation = quat_shining((0, 0, -1))
    sc.lamps.append(la)
    sc.add_volume(F.fog_volume([-5, -5, -0.1], [5, 5, 5], 30.0, color=(1, 1, 1), anisotropy=0.0, voxels=32))
    with FilmRenderer(sc, "vulkan") as r:
        r.render(64, seed=1)
        img = np.asarray(r.image("srgb"), np.float64).mean(-1)  # linear Rec.709
    # the cone (half angle 10 deg from 3 m up) is about 1 m wide at the camera's focus plane: the middle columns
    beam = img[4:16, w // 2 - 2:w // 2 + 2].mean()
    side = np.concatenate([img[4:16, :6], img[4:16, -6:]], 1).mean()
    assert beam > 3.0 * side, (beam, side)



def test_equiangular_lamp_light_in_fog_is_the_same_light_with_less_noise(monkeypatch):
    """VOL_EQUI (film.slang): lamp light in fog by equiangular samples along each segment gives the same picture as
    lamp light at delta tracking's scatter events (within noise), with less noise (docs/plans/lighting.md)."""
    if not _vulkan_ok():
        pytest.skip("no Vulkan device (install mesa-vulkan-drivers)")
    from orrunrender.look import quat_shining
    from orrunrender.scene import Camera, Lamp
    from orrunrender.slang import FilmRenderer

    w = 24
    sc = Scene(camera=Camera(position=(0, -8, 1.5), target=(0, 0, 1.5), fov_deg=50, width=w, height=w), max_bounces=1)
    sc.add_material(albedo=(0.0, 0.0, 0.0))
    sc.add_mesh("far", [[50, 50, -50], [51, 50, -50], [50, 51, -50]], [[0, 1, 2]], 0)
    la = Lamp(kind="point", power=1000.0, position=(0, 0, 3), radius=0.05, name="bulb")
    la.rotation = quat_shining((0, 0, -1))
    sc.lamps.append(la)
    sc.add_volume(F.fog_volume([-5, -5, -0.1], [5, 5, 5], 30.0, color=(0.9, 0.9, 0.9), anisotropy=0.3, voxels=16))
    out = {}
    for eq in (False, True):
        ims = []
        monkeypatch.setattr(FilmRenderer, "vol_equiangular", eq)
        for seed in (1, 2):
            with FilmRenderer(sc, "vulkan") as r:
                r.render(96, seed=seed)
                ims.append(np.asarray(r.image("srgb"), np.float64).mean(-1))
        out[eq] = (0.5 * (ims[0] + ims[1]).mean(), np.sqrt(np.mean((ims[0] - ims[1]) ** 2) / 2))
    (m0, n0), (m1, n1) = out[False], out[True]
    assert m1 == pytest.approx(m0, rel=0.03), (m0, m1)
    assert n1 < 0.8 * n0, (n0, n1)


def test_a_lamp_lights_the_air_more_or_less_than_things():
    """A look lamp's ``volume`` factor (Blender's Volume Scatter): in a scene with a volume the film kernel gets one lamp for things
    and one for the air; the live view, which draws no volumes, and the scene's own list keep the one lamp."""
    fog = {"visibility": 15.0, "lo": (-1.0, -1.0, 0.0), "hi": (1.0, 1.0, 2.0)}

    def lit(*volumes, kind="spot", **look):
        sc = Scene()
        lights = [{"name": f"key{i}", "kind": kind, "power": 100.0, "position": (i, 0.0, 3.0), "volume": v} for i, v in enumerate(volumes)]
        _, notes = apply_look(sc, {"lights": lights, **look})
        assert len(sc.lamps) == len(volumes) == len(sc.with_lamp_geometry().scene.meshes) or kind == "sun"
        return sc, notes

    sc, notes = lit(2.5, 1.0, 0.0, atmosphere=fog)
    assert not notes
    things, plain, only, air = sc._air_lamps()  # the numbers of the first three stay
    assert plain.seen is None and [la.power for la in (things, plain, only)] == [100.0] * 3
    assert things.seen.diffuse and not things.seen.volume and not only.seen.volume
    assert air.name == "key0" and air.power == 250.0 and air.seen.volume and not (air.seen.diffuse or air.seen.glossy or air.seen.shadow)
    assert len(sc.with_lamp_geometry(air=True).scene.meshes) == 4
    clear, _ = lit(2.5)
    assert len(clear._air_lamps()) == 1 and clear._air_lamps()[0].seen is None  # nothing in the air: nothing to split
    clear.add_volume(sc.volumes[0])  # smoke that comes after the look
    assert len(clear._air_lamps()) == 2
    assert any("volume" in n for n in lit(0.0, kind="sun", atmosphere=fog)[1])  # said: the sun has no such factor yet
