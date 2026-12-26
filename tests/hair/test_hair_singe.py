# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair H7d: singeing. Fibres in hot gas heat up; past ~200 C keratin shrivels, crinkles and chars."""

import numpy as np
import pytest

from orrunfx.core.commands import Engine
from orrunfx.core.nodegraph import Graph

pytestmark = pytest.mark.usefixtures("vulkan")


def _solver(e, kind):
    return Graph(e.scene.graph).solver_node(kind)


def _torch(temperature: float) -> Engine:
    """Hair hanging from a head, a hot source just under its tips (a candle-sized flame of hot air)."""
    e = Engine()
    e.create_node("sphere_mesh", "body", {"radius": 0.1, "rows": 24, "columns": 48, "center": [0, 0, 1.0]})
    e.create_node("hair_roots", "roots", {"count": 120, "seed": 1})
    e.create_node("groom_fibres", "groom", {"kind": "hair", "length": 0.2})
    for a in [("body", "geometry", "roots", "skin"), ("roots", "roots", "groom", "roots"),
              ("body", "geometry", "groom", "skin")]:
        e.connect(*a)
    e.create_node("hair_object", "mane", {})
    e.connect("groom", "fibres", "mane", "fibres")
    e.connect("body", "geometry", "mane", "body")
    e.create_node("gas_domain", "air", {"lo": [-0.4, -0.4, 0.6], "hi": [0.4, 0.4, 1.3], "voxel_size": 0.025,
                                         "sides": "open", "pad": 1, "max_tiles": 64})  # (a budget: open air is slow)
    e.set_coupling("gas", "hair", "field")
    e.connect("air", "objects", _solver(e, "gas"), "objects")
    e.create_node("gas_source", "torch", {"center": [0.12, 0.0, 0.82], "size": [0.08, 0.08, 0.06],
                                          "velocity": [0.0, 0, 0.5], "temperature": temperature, "density": 0.2})
    e.connect("torch", "objects", _solver(e, "gas"), "objects")
    e.connect("mane", "objects", _solver(e, "hair"), "objects")
    return e


@pytest.mark.slow
def test_hair_in_a_flame_singes_and_shrivels_and_hair_away_from_it_does_not():
    e = _torch(600.0)
    e.step(24)
    hair = e.sim.solvers["hair"]
    s = hair.solvers["mane"]
    L0 = np.linalg.norm(np.diff(s.heat._base, axis=1), axis=2).sum(1)
    st = e.get_scene_stats()["hair"]["objects"]["mane"]
    assert st["max_fibre_temperature"] > 330.0 and st["max_char"] > 0.9 and st["singed_points"] > 20
    c = s.heat.chars(s.S, s.n)
    L = np.linalg.norm(np.diff(s._rest_P, axis=1), axis=2).sum(1)
    hit = c.max(1) > 0.5
    cold = c.max(1) == 0.0
    assert hit.any() and cold.sum() > 30
    assert (L[hit] < L0[hit] - 1e-4).all() and np.median(L[hit] / L0[hit]) < 0.7  # singed fibres shrivel
    assert np.allclose(L[cold], L0[cold], rtol=1e-6)  # fibres the heat never reached are untouched
    _seg, rgb = hair.segments("mane")
    assert rgb.min() < 0.05  # charred stretches drawn dark


@pytest.mark.slow
def test_warm_air_does_not_singe():
    e = _torch(120.0)  # 140 C: hot, but under keratin's ~200 C
    e.step(12)
    st = e.get_scene_stats()["hair"]["objects"]["mane"]
    assert st["max_fibre_temperature"] > 50.0 and st["singed_points"] == 0 and st["max_char"] == 0.0
