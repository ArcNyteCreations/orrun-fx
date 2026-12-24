# SPDX-License-Identifier: GPL-3.0-or-later
"""Trees as they are grown, against trees that were measured (Tallo, Jucker et al. 2022, CC BY 4.0)."""

from __future__ import annotations

import json
from importlib.resources import files

import numpy as np
import pytest

from orrunfx.core.plant_nodes import Recipe
from orrunfx.plants.presets import preset, presets

TALLO = json.loads((files("orrunfx.plants") / "data" / "tallo.json").read_text(encoding="utf-8"))["species"]
MEASURED = [k for k, s in presets().items() if s.measured]
TREES = [k for k, s in presets().items() if s.form == "tree"]
SLIM = {"poplar"}  # the Lombardy poplar is a form bred for its narrow crown; Tallo has the wild tree


def size(p) -> tuple[float, float]:
    """(height, mean crown radius) of a grown plant."""
    P = np.concatenate([o.P for o in p.leafy.parts.values() if len(o)] + [p.wood.P])
    ways = np.linspace(0, np.pi, 8, endpoint=False)
    return float(P[:, 2].max()), float(np.mean([np.ptp(P[:, :2] @ [np.cos(a), np.sin(a)]) for a in ways]) / 2)


def between(rows, d: float, key: str) -> tuple[float, float]:
    """The 5 to 95 % range of trees with a trunk of ``d`` cm."""
    rows = [r for r in rows if r[key]]
    if not rows:
        return 0.0, np.inf
    x = np.log([r["d"] for r in rows])
    return tuple(float(np.interp(np.log(d), x, [r[key][i] for r in rows])) for i in (0, 2))


@pytest.mark.parametrize("kind", MEASURED)
def test_a_grown_tree_has_the_size_of_measured_ones(kind):
    s = preset(kind)
    for share in (0.35, 1.0, 1.6):
        age = min(s.age * share, s.most_age)
        h, r = size(Recipe(s, age, 3).grow("middle"))
        rows, d = TALLO[s.measured], s.trunk(age)
        low, high = between(rows, d, "h")
        assert low <= h <= high, f"{age:.0f} years: {h:.1f} m tall, measured {low:.1f} to {high:.1f}"
        low, high = between(rows, d, "r")
        assert (kind in SLIM or low <= r) and r <= high, f"{age:.0f} years: crown {r:.1f} m, measured {low:.1f} to {high:.1f}"


@pytest.mark.parametrize("kind", TREES)
def test_every_tree_gets_a_crown_at_any_age_and_seed(kind):
    s = preset(kind)
    for share in (0.5, 1.0, 1.6):
        for seed in (1, 2, 3):
            age = min(s.age * share, s.most_age)
            p = Recipe(s, age, seed).grow("middle")
            assert len(p.leafy.parts.get("leaf", ())) >= 150, f"{age:.0f} years, seed {seed}"
            assert size(p)[1] > 0.6 * s.reach(age), f"{age:.0f} years, seed {seed}"
