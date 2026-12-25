# SPDX-License-Identifier: GPL-3.0-or-later
"""Grass that has stood a while (herb.worn): snapped, bitten off and dry blades; at 0 it is the grass it always was."""

import numpy as np
import pytest

from orrunfx.core import nodegraph  # noqa: F401  (registers the plant nodes)
from orrunfx.plants.foliage import sheets
from orrunfx.plants.mesh import leaf_colours
from orrunfx.plants.plant import plant, summer
from orrunfx.plants.presets import preset
from orrunfx.plants.species import changed
from orrunfx.plants.stand import patch


def leaves(p):
    return {k: o for k, o in p.leafy.parts.items() if k.startswith("leaf")}


@pytest.mark.parametrize("detail", [0, 1, 2])
def test_worn_blades_differ_and_stay_sound(detail):
    s = changed(preset("lawn grass"), herb={"worn": 1.0, "count": 400})
    p = plant(s, seed=3, detail=detail)
    parts = leaves(p)
    assert len(parts) == 11 and sum(map(len, parts.values())) == 400
    for o in parts.values():
        P, T, *_ = sheets(o)
        assert np.isfinite(P).all() and T.max() < len(P)
    # bitten ones end in a width, whole ones in a point
    end = lambda o: np.ptp(o.sheet.P[o.sheet.at[:, 0] >= o.sheet.at[:, 0].max() - 1e-9][:, 1])  # noqa: E731
    assert end(parts["leaf8"]) > 0.3 * s.leaf.wide and end(parts["leaf"]) < 1e-9
    # a snapped one hangs over: its end is lower than where it broke
    q = parts["leaf5"].sheet
    assert q.P[q.at[:, 0].argmax(), 0] < q.P[:, 0].max() - 0.2
    dry = np.concatenate([o.dry for o in parts.values()])
    assert 0.2 < (dry > 0).mean() < 0.5
    o = max(parts.values(), key=lambda o: o.dry.max())
    c = leaf_colours(p, o)[0]
    assert c[o.dry.argmax(), 0] > c[o.dry.argmin(), 0]  # straw is redder than green


def test_fresh_grass_is_unchanged():
    p = plant(preset("lawn grass"), seed=3, detail=1)
    assert set(leaves(p)) == {"leaf", "leaf1", "leaf2"} and all(o.dry is None for o in leaves(p).values())


def test_a_worn_patch_has_the_same_number_of_blades():
    s = preset("lawn grass")
    w = changed(s, herb={"worn": 0.7})
    a, b = (patch(k, 1, summer(k), "near", 1.0, 60.0, 1.0) for k in (s, w))
    assert 0.8 < len(b.P) / len(a.P) < 1.6 and np.isfinite(b.P).all()
