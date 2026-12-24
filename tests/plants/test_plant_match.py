# SPDX-License-Identifier: GPL-3.0-or-later
"""Plants made simply for far away cover as much of the picture as full ones, in the same colour (docs/PLANTS.md "Distance")."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from orrunfx.core import nodegraph  # noqa: F401
from orrunfx.plants import match as M
from orrunfx.plants.plant import plant, summer
from orrunfx.plants.presets import preset, presets
from orrunfx.plants.shape import LEVELS
from orrunfx.plants.species import changed

SQUARE = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1.0]]), np.array([[0, 1, 2], [0, 2, 3]])


def test_what_is_seen_is_the_area_and_the_nearest_colour():
    P, T = SQUARE
    red, blue = np.tile([1.0, 0, 0], (4, 1)), np.tile([0, 0, 1.0], (4, 1))
    area, colour = M.seen(P, T, red, 0.004, ways=(0.0,))
    assert area == pytest.approx(1.0, rel=0.02)
    assert np.allclose(colour, [1, 0, 0])
    both = np.concatenate([P + [0, 1, 0], P]), np.concatenate([T, T + 4]), np.concatenate([red, blue])
    area, colour = M.seen(*both, 0.004, ways=(0.0,))
    assert area == pytest.approx(1.0, rel=0.02)
    assert np.allclose(colour, [0, 0, 1])


def test_every_plant_that_comes_with_the_app_has_been_measured():
    """Made with: python -m orrunfx.plants.match"""
    kept = M._kept()
    for name, s in presets().items():
        assert set(kept.get(M.name_of(s), {})) == set(M.levels_of(s)), f"{name}: run python -m orrunfx.plants.match"


@pytest.mark.parametrize("kind", ["oak", "birch", "spruce", "hazel", "acacia"])
def test_far_plants_match_in_leaf_and_bare_whatever_their_seed(kind):
    s = preset(kind)
    f, px = LEVELS["near"], max(s.tall(s.age), 2 * s.reach(s.age)) / M.ACROSS
    for seed, state in ((9, summer(s)), (6, replace(summer(s), left=0.0, open=0.0))):
        area, colour = M._look_at([plant(s, s.age, seed, state, f.detail, f.budget)], f, M.PLAIN, px)
        for name in ("middle", "far"):
            L = LEVELS[name]
            a, c = M._look_at([plant(s, s.age, seed, state, L.detail, L.budget)], L, M.fit_for(s, name), px)
            assert a == pytest.approx(area, rel=0.05), f"{name}, seed {seed}"
            assert c.mean() == pytest.approx(colour.mean(), rel=0.05), f"{name}, seed {seed}"


def test_a_plant_of_your_own_is_measured_when_it_is_needed():
    s = changed(preset("daisy"), leaf={"length": 0.06})
    assert M.name_of(s) not in M._kept()
    got, best = M.fit_for(s, "far"), M.measure(s, "far")[0]  # quickly, and about as well
    assert got == M.measure(s, "far", quick=True)[0] and got.wide == pytest.approx(best.wide, rel=0.05) and got.tint == pytest.approx(best.tint, rel=0.05)
    assert M.fit_for(s, "close") is M.PLAIN
    assert M.name_of(changed(s, name="Other")) == M.name_of(s)
