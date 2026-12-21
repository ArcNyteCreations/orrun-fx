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


def test_apply_look_adds_fog_unless_smoke_is_there():
    look = {"world": {"kind": "const", "color": (0.1, 0.1, 0.1)}, "lights": [], "materials": {},
            "atmosphere": {"visibility": 15.0, "lo": list(LO), "hi": list(HI), "anisotropy": 0.4}}
    sc = Scene()
    _, notes = apply_look(sc, look)
    assert len(sc.volumes) == 1 and sc.volumes[0].name == "fog" and not any("fog" in n for n in notes)
    sc2 = Scene()
    sc2.add_volume(F.fog_volume((0, 0, 0), (1, 1, 1), 5.0, voxels=8))
    _, notes = apply_look(sc2, look)
    assert len(sc2.volumes) == 1 and any("already has a volume" in n for n in notes)
    _, notes = apply_look(Scene(), {**look, "atmosphere": {"visibility": 15.0}})
    assert any("needs a box" in n for n in notes)
